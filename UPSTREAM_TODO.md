# Upstream TODO — SearchLibrium

Items deferred from the 2026-08 session. The driver-level workarounds in
`IMOVE/gonzalo/search_mode_choice.py` fully cover these for current runs;
this file tracks what is needed to fold them into the library properly.

---

## 1. Fix `SearchLibrium/mixedrrm.py` (MixedRandomRegret is broken)

**Status:** rewrite attempted (2026-08-26), reverted — kernel layout does not
match the internal evaluation path. Original file restored; nothing broken
was committed.

**Diagnosis (confirmed):**
- `fit()` ignores `randvars` entirely — never builds `rvdist`
- the neg-log-likelihood is constant in the parameters (probabilities are
  computed from raw draws; β never enters), so SLSQP "optimises" a constant
- raw standard-normal draws are applied directly as taste weights
- no JAX path

**Rewrite approach that was attempted** (keep this design):
subclass `MixedLogit`, inherit everything, override only:
- `_jax_mxl_negloglik(...)` — replace the RUM softmax kernel with pairwise
  regret: `R_j = Σ_{k≠j} Σ_m softplus(β·(x_km − x_jm))`, then
  `p = softmax(−R)` over j; keep the parent's panel-product/draw-mean tail,
  reg/sd penalties, and beta-layout block verbatim.
- `compute_probabilities(...)` — NumPy mirror of the same kernel for the
  non-JAX path / post-fit probabilities.

**Where it stalled:** broadcasting shapes inside `_evaluate_solution`'s real
pipeline diverged from minimal standalone repros (rvidx/Kr observed as 3 on
specs with a single random var). Next step: attach a debugger to
`Search._evaluate_solution` (search.py ~L4473 → L4570) **on the real onsite
data**, dump `Xnames / fxidx / rvidx / rvdist / X.shape` at the point where
the kernel is called, and align the kernel's axis layout to what actually
arrives. A synthetic repro alone reproduces different shapes — do not trust
it.

**Acceptance test:** on synthetic panel data with a known triangular random
coefficient (μ=−1.4, σ=0.9, see
`AppData/Local/Temp/opencode/test_upstream_fixes.py` for the harness),
the fit recovers the SD with p<0.15 under the JAX path, and `rvdist='t'`
keeps per-draw weights bounded in [μ−σ, μ+σ].

## 2. Port driver-level objectives into the library (optional)

`search_mode_choice.py` (gonzalo) currently carries, as runtime
monkeypatches/subclasses:
- `MultiCriterionSA` / `MultiCriterionAGDS` — inject `nsig` +
  `test_mae`(=1 − OOS accuracy) via the new `compute_objective` hook or
  `update_objectives` override
- strict group-significance counting (`_count_insig_groups`) incl. sd.*
- gentle attrition culling, AS-pool fixes, wide-name summarise

These could become first-class Parameters options (e.g.
`params.extra_objectives = {...}`) once consumers agree on the interface.

## 3. Already upstreamed (commit daadd54)

- `Search.compute_objective(metric, sol)` hook ✓
- `DiscreteChoiceModel.oos_metrics(df_test, ...)` ✓

Push `main` and re-run jobs to pick these up
(`job_mode_choice_search.pbs` force-reinstalls from git at start).

## Larch 6 compatibility audit (issue #22)

The optional adapter is restricted to Larch 6.0.x; the CI integration job
pins 6.0.46. Other 6.0 patch releases have not been independently audited.
With Python 3.12, Larch 6.0.46, sharrow 2.16.2, JAX 0.12.1, pandas 3.1.2
and NumPy 2.4.6, the Larch compatibility, genome and integration tests pass
when IPython is installed. Without IPython the JAX optimizer imports
`larch.model.dashboard` and fails with `ModuleNotFoundError`; the Larch
extra now supplies it. Upstream should declare that dependency or avoid
importing its notebook dashboard for non-notebook fits.

Issue #1's graph-None guards and DataTree membership wiring are present,
including the shared `_graph_none_guard` and `_qut_membership_wiring`
markers. The adapter now preserves the root Dataset's actual case coordinate
in the membership skeleton, instead of guessing a dimension and replacing
IDs with a range. A DataTree with `groupid` and an unwired membership model
is rejected: callers must provide a correctly grouped membership model.
For an upstream reproduction, construct `LatentClass(lx.Model(), classes,
datatree=lx.DataTree(main=dataset))` with an IDCA dataset and inspect
`class_membership_model.datatree`: stock 6.0.46 leaves it unset, whereas a
Dataset input takes a wiring branch. Upstream should implement DataTree
and grouped membership wiring without losing case/group identifiers.

`NumbaModel.d_logloss` defaults to `stop_case=-1`, which drops the last case
from the gradient SLSQP/BFGS follow (the objective uses every case), so numba
fits stop short of the maximum while reporting success. Reproduce on stock
6.0.46 by comparing `d_logloss(x)` with `-d_loglike(x) / total_weight()`.
Patched as `numba_d_logloss_all_cases` in `larch_compat.py`; report upstream.

The remaining compatibility shims are process-wide monkey patches:
ridge-adjusted Numba Hessian and JAX covariance, logsums signature adaptation,
covariance/parameter-frame synchronization, and the two issue #1 guards.
Only the latter two have direct compatibility regression tests; the numerical
patches need independent weighted/held-fast parameter and inference tests
before their correctness can be claimed. In particular, they are not yet
isolated from Larch's numerical backends. Tests do not yet establish
out-of-sample prediction, serialization round trips, panel membership
alignment, or finite-difference gradients across all Larch wrappers.
These limitations remain open; the pinned CI job is not a full numerical
certification.

## 4. MNL availability path returns zero standard errors — fixed and merged

**Status:** fixed in PR #9 (`copilot/fix-mnl-covariance-estimation`), merged
to `main` as `7db50f9` on 2026-12-07 after CI went green on 3.10/3.11/3.12.  The JAX path now
builds the observed-information inverse at the optimum with a central
finite-difference fallback and reports `covariance_status` /
`covariance_message` separately from convergence; probabilities normalise
over available alternatives only; AIC/BIC are formed from the unpenalised
likelihood so the singularity guard can no longer move rankings.  Two known
gaps remain: the SciPy (non-JAX) path still uses a score-outer-product
approximation rather than observed information, and the unpenalised-criteria
gate is `type(self) is MultinomialLogit`, so MNL subclasses (`NestedLogit`,
`CrossNestedLogit`, `MultiLayerNestedLogit`, `MultinomialProbit`,
`LogisticRegression`) keep the old covariance-driven penalty.

**Originally:** confirmed 2026-11-19 while building the HHTS latent-class
benchmark (`benchmarks/lc_ml_hhts.py`).

**Symptom:** fitting `MultinomialLogit` with a non-trivial `avail` mask gives
a sensible log-likelihood and coefficients, but every `stderr` is exactly
zero.  The singularity guard in `_choice_model.post_process` then adds a
200-point BIC penalty, so every specification looks "ill-conditioned" and the
search ranks the wrong models.  `fit_mnl` without `avail` returns normal SEs.

**Why it matters:** availability is the realistic mode-choice setup; the
benchmark currently disables it for the pooled/per-class search arms to keep
the comparison clean (`--use-availability` only affects the latent-class fit).

**Likely cause:** the JAX optimisation path (`MultinomialLogit.optimize`)
does not populate `self.Hinv`, and the `result.hess_inv` fallback is absent
for the default SLSQP path.  Note also the reversed assignment at
`multinomial_logit.setup`:
`self.function_hessian = compute_hessian_inverse_dummy if return_hess else compute_hessian_inverse`.

**Acceptance test:** on the HHTS mode frame, a full-variable MNL with
`avail` returns non-zero, finite SEs and no `[singularity]` penalty, and the
search's BIC ranking matches a manually computed OPG Hessian.

## 5. Probit usage example

Carried over from the deleted `src/SearchLibrium/TODO.txt` ("make sure there's
a probit example").  `MultinomialProbit` exists but neither a notebook nor a
README section exercises it; add one alongside `notebooks/mnl_example.ipynb`.

## 6. Package-source hygiene (issue #7)

Done 2026-12-07:

- removed `src/SearchLibrium/DATA_SYNTHE_ASC.csv`, a 24 MB copy that was
  byte-identical to `data/DATA_SYNTHE_ASC.csv`;
- removed the committed `src/SearchLibrium/sa_runs/` tree (105 generated
  files), `test_output.txt` (9 MB), `run_debug.txt`, `lc_test_output.txt`,
  `Mode_Activity_Nested_Results.txt`, `progress.txt`, `results.txt` and the
  `siman_*[1].txt` dumps;
- removed tracked `.idea/` metadata and the stale nested copies of
  `pyproject.toml` and `.github/` inside the package directory;
- moved `main_debug.py`, `test_lc_de.py`, `test_sapbil_vs_banditsa.py`,
  `test_mario_searches.py` and `Mode_Activity_Nested.py` to `scripts/debug/`,
  `batch_jobs.pbs` to `scripts/`, and both notebooks to `notebooks/`;
- `.gitignore` now covers `sa_runs/`, `results/`, run dumps and `.idea/`.

- resolved the `SEARCH_SM_MARIO.py` question: it is a research script, not a
  supported wrapper (nothing imports it and it carried top-level fit/search
  code), so it moved to `scripts/debug/`.  While moving it, the bare
  `pd.read_csv("SM_XX2")` filename became a repo-relative
  `data/SM_XX2.csv` lookup and the retired `searchlogit` / unused `xlogit`
  imports were replaced with the current `SearchLibrium` modules;
- fixed the hard-coded absolute data path in
  `scripts/debug/Mode_Activity_Nested.py` (a QUT OneDrive path on a former
  machine) to `<repo>/data/DATA_SYNTHE_ASC.csv`.

- the moved `scripts/debug/test_*.py` files are now `check_*.py`, so a pytest
  run pointed at that directory collects nothing;
- removed the tracked `old_code/` tree (24 files, 1.9 MB of pre-rename
  `searchlogit` modules); it stays recoverable from git history;
- added `data/README.md`, which states which three datasets ship inside the
  wheel and that every other CSV in `data/` is research-only.

Still open:

- `benchmarks/` and root-level `data/` were left untouched (out of scope).
