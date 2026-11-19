# HHTS ML-membership latent-class stress test

- Seeds: [0, 1]
- Classes: 2
- Data: 18,846 tours / 14,490 persons
- Train share: 0.7

## BIC arithmetic

`delta_bic` is the *difference* `BIC(membership) - BIC(fixed)`; a
negative value is an improvement.  `bic_formula_ok` re-computes
`ln(n_panels) * num_params - 2 * loglik` from the fitted parameter
count and checks it against the model's reported BIC.

| Seed | Fixed BIC | Membership BIC | Delta BIC | Delta loglik | Delta params | Placebo delta BIC | Formula OK |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0 | 29,412.67 | 24,187.26 | -5,225.42 | +2,635.77 | 5 | +44.28 | True |
| 1 | 29,536.19 | 24,348.91 | -5,187.29 | +2,616.70 | 5 | +42.14 | True |

## Held-out latent-class performance

| Seed | Fixed LL/choice | Membership LL/choice | Delta LL/choice | Fixed acc | Membership acc | ML AUC |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | -1.0780 | -0.8745 | +0.2036 | 0.561 | 0.704 | 0.877 |
| 1 | -1.0887 | -0.8969 | +0.1918 | 0.558 | 0.697 | 0.871 |

## Aggregate

```
                                 mean       std         min         max
fixed_bic                  29474.4319   87.3401  29412.6731  29536.1907
member_bic                 24268.0817  114.3024  24187.2577  24348.9057
delta_bic                  -5206.3502   26.9623  -5225.4155  -5187.2850
delta_loglik                2626.2365   13.4812   2616.7039   2635.7691
delta_params                   5.0000    0.0000      5.0000      5.0000
placebo_delta_bic             43.2113    1.5086     42.1446     44.2781
ml_cv_auc                      0.8740    0.0044      0.8709      0.8771
ml_cv_accuracy                 0.8144    0.0019      0.8131      0.8157
fixed_test_ll_per_choice      -1.0834    0.0076     -1.0887     -1.0780
member_test_ll_per_choice     -0.8857    0.0159     -0.8969     -0.8745
delta_test_ll_per_choice       0.1977    0.0083      0.1918      0.2036
fixed_test_accuracy            0.5598    0.0023      0.5582      0.5614
member_test_accuracy           0.7002    0.0051      0.6966      0.7038
```

## Reading the result

- BIC is positive in both arms.  The negative number is only the
  `delta_bic` (membership minus fixed); lower BIC is better.
- The delta decomposes exactly into `delta_params * ln(n) -
  2 * delta_loglik`.
- The placebo arm permutes the selected membership covariates within
  people.  It keeps the parameter penalty but destroys the signal, so
  its BIC should not improve like the real membership model.
- Held-out latent-class log-likelihood is the cleanest check that the
  membership equation generalises rather than memorising the training
  classes.