# Model registry and search controls (#51)

Working plan for the draft PR. It separates what `main` already provides from
what #51 still needs, so the PR adds only the missing pieces.

## Already on main (from #50, PR #53)

- `ExperimentConfig` with strict YAML/JSON loading and a capability table.
  Only NumPy MNL is runnable; other model/backend pairs are rejected.
- Separate estimation and selection objectives (`selection_objective`,
  `selection_direction`).
- Grouped holdout, grouped CV with a reserved test set, and temporal holdout.
- `Experiment.search_candidates()`: comparable-config check, failed or
  non-converged candidates cannot win, deterministic tie-break by index,
  search-history artifact.

PR #59 (open) adds BI-ACDC CL/MXL, spatial holdout and warm starts to the same
path. This branch should be rebased on it once it merges.

## Remaining for #51

1. Registry module: one entry per model family with maturity
   (`stable`/`beta`/`experimental`), supported backends, supported
   validation methods and the test evidence that gates it. The capability
   table in `ExperimentConfig` should read from this registry.
2. Search-space schema: covariates, interactions with hierarchy,
   nesting graphs, latent dimensions, parameter bounds and candidate budget,
   validated before any fit.
3. Comparability guard: reject ranking candidates whose likelihoods are not
   comparable (joint hybrid vs choice-only, panel vs cross-sectional BIC).
4. Candidate records: add seed, wall time, failure reason and boundary
   diagnostics to every history entry.
5. Gating: nested and hybrid families stay unrunnable until their numerical
   and recovery tests pass.

## Tests to add

- Unsupported family/backend/validation combinations rejected from the registry.
- Generated candidates respect hierarchy and within-choice-set identification.
- No group overlaps across train/validation/test for every split method.
- Same config and seed reproduce candidate order and rankings.
- Singular, non-converged or non-comparable candidates never win.
- A family marked experimental cannot be run without an explicit opt-in.
