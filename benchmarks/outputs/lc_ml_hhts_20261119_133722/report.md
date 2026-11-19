# HHTS latent-class membership discovery benchmark

- Source run: `Z:\test_runs_tours\code\runs\safety_baseline__27333960.aqua`
- Tours: **18,846** / persons: **14,490**
- Mode shares: DA 0.419, SR 0.410, Walk 0.112, Bike 0.019, Transit 0.040

## Latent-class segmentation

- Classes: **2**
- Shares: 0.610, 0.390
- Log-likelihood: **-14,476.97**
- BIC: **29,129.21**
- Converged: **True** (58 EM iterations)

## ML membership model

- Selected covariates: **is_joint_traveller, joint_party_n, cdap_M, CARLICENCE, vehrd**
- Cross-validated accuracy: **0.813**
- Cross-validated AUC: **0.876**
- Cross-validated log-loss: **0.4424**

### Permutation importance

| Covariate | Importance (neg log-loss) |
|---|---:|
| is_joint_traveller | +0.1682 (+/- 0.0038) |
| joint_party_n | +0.0525 (+/- 0.0012) |
| cdap_M | +0.0177 (+/- 0.0011) |
| CARLICENCE | +0.0175 (+/- 0.0006) |
| vehrd | +0.0161 (+/- 0.0007) |
| AGEGROUP | +0.0155 (+/- 0.0004) |
| n_joint_tours_hh | +0.0154 (+/- 0.0005) |
| cdap_N | +0.0135 (+/- 0.0009) |
| rlhp | +0.0106 (+/- 0.0001) |
| WORKSTAT | +0.0097 (+/- 0.0002) |
| incp | +0.0096 (+/- 0.0003) |
| sexp | +0.0079 (+/- 0.0003) |
| bikes | +0.0073 (+/- 0.0001) |
| incp_imputed | +0.0072 (+/- 0.0004) |
| hh_1person | +0.0066 (+/- 0.0003) |

### Compact membership logit

```
                    class_0  class_1
is_joint_traveller      0.0   -0.938
joint_party_n           0.0   -0.617
cdap_M                  0.0    0.507
CARLICENCE              0.0    0.045
vehrd                   0.0    0.081
intercept               0.0   -0.079
```

### Decision-tree rules

```
|--- joint_party_n <= 1.000
|   |--- cdap_M <= 0.500
|   |   |--- vehrd <= 0.500
|   |   |   |--- class: 1
|   |   |--- vehrd >  0.500
|   |   |   |--- class: 1
|   |--- cdap_M >  0.500
|   |   |--- vehrd <= 1.500
|   |   |   |--- class: 1
|   |   |--- vehrd >  1.500
|   |   |   |--- class: 1
|--- joint_party_n >  1.000
|   |--- cdap_M <= 0.500
|   |   |--- CARLICENCE <= 0.500
|   |   |   |--- class: 0
|   |   |--- CARLICENCE >  0.500
|   |   |   |--- class: 0
|   |--- cdap_M >  0.500
|   |   |--- joint_party_n <= 2.500
|   |   |   |--- class: 0
|   |   |--- joint_party_n >  2.500
|   |   |   |--- class: 0
```

## LC refit with ML-selected membership

- Log-likelihood: **-11,869.10**
- BIC: **23,959.59** (delta vs fixed shares: -5,169.61)
- Converged: **True**

## Search results

| Arm | Train BIC | Test log-lik/choice | Test accuracy |
|---|---:|---:|---:|
| Pooled SearchLibrium | 30805.68 | -1.1643 | 0.424 |
| Segmented (hard ML classes) | 22410.65 | -1.0353 | 0.686 |
| Segmented (soft ML membership) | - | -0.9764 | 0.680 |

Pooled specification:

```
{
  "asvars": [
    "asc_Bike",
    "asc_Transit",
    "asc_Walk",
    "crash",
    "tt"
  ],
  "isvars": [],
  "randvars": {},
  "bcvars": [],
  "model_n": "multinomial",
  "bic": 30805.68260009686,
  "aic": 30768.25335687938,
  "loglik": -15379.12667843969,
  "converged": true
}
```

Class-specific specifications:

```
[
  {
    "asvars": [
      "asc_Bike",
      "asc_SR",
      "asc_Transit",
      "asc_Walk",
      "inc_transit",
      "tt"
    ],
    "isvars": [],
    "randvars": {},
    "bcvars": [],
    "model_n": "multinomial",
    "bic": 13845.06818258299,
    "aic": 13803.41812475083,
    "loglik": -6895.709062375415,
    "converged": true
  },
  {
    "asvars": [
      "asc_Bike",
      "asc_SR",
      "asc_Transit",
      "asc_Walk",
      "crash",
      "inc_transit",
      "tt"
    ],
    "isvars": [],
    "randvars": {},
    "bcvars": [],
    "model_n": "multinomial",
    "bic": 8565.57922739643,
    "aic": 8525.873739203746,
    "loglik": -4256.936869601873,
    "converged": true
  }
]
```

Runtime: {'data_sec': 14.8, 'lc_fit_sec': 22.9, 'membership_sec': 42.1, 'membership_refit_sec': 6.8, 'pooled_search_sec': 32.9, 'class_search_sec': 43.0}

## How to read this

- The LC fit is a *fixed-share* EM fit; the ML classifier is trained on
  its posterior labels.  CV scores are therefore pseudo-label scores,
  not gold-standard classification accuracy.
- Per-class searches use hard ML assignments; the soft arm mixes the
  class-specific choice probabilities with the membership probabilities.
- Availability flags were constructed but not used in this run; pass `--use-availability` to let the LC fit use them.  The MNL search arms ignore availability until the Hessian SE path is fixed.
- Test log-likelihood is the primary comparison because the pooled and
  segmented arms have different parameter counts.