# Foundation-model features: lung1

420 patients, 372 deaths. Frozen encoder features (released by the authors) -> in-fold standardisation + PCA(10) -> ridge Cox. Repeated 5-fold CV x 10 on frozen splits (splits.csv); 1000 bootstrap resamples; 95% percentile intervals. All models are evaluated on the same patients.

The first 10 principal components explain 69.2% of the feature variance.

## Discrimination (out-of-fold)

| Model | C-index (95% CI) | AUC 12 mo (95% CI) | AUC 24 mo (95% CI) | AUC 36 mo (95% CI) |
|---|---|---|---|---|
| volume | 0.586 (0.553 to 0.618) | 0.631 (0.573 to 0.685) | 0.638 (0.582 to 0.690) | 0.645 (0.586 to 0.700) |
| clinical | 0.542 (0.508 to 0.572) | 0.541 (0.473 to 0.598) | 0.567 (0.509 to 0.621) | 0.571 (0.511 to 0.628) |
| handcrafted | 0.581 (0.550 to 0.611) | 0.641 (0.583 to 0.695) | 0.632 (0.578 to 0.685) | 0.645 (0.586 to 0.699) |
| fm | 0.571 (0.540 to 0.605) | 0.652 (0.597 to 0.706) | 0.600 (0.548 to 0.657) | 0.585 (0.528 to 0.649) |
| clinical+volume | 0.568 (0.534 to 0.600) | 0.589 (0.525 to 0.646) | 0.603 (0.548 to 0.655) | 0.605 (0.549 to 0.660) |
| clinical+handcrafted | 0.582 (0.550 to 0.611) | 0.629 (0.567 to 0.686) | 0.627 (0.567 to 0.679) | 0.646 (0.590 to 0.699) |
| clinical+fm | 0.570 (0.537 to 0.600) | 0.618 (0.555 to 0.677) | 0.603 (0.549 to 0.656) | 0.591 (0.536 to 0.647) |

## Paired C-index differences

| Comparison | Delta C (95% CI) | CI excludes 0 |
|---|---|---|
| fm - volume | -0.014 (-0.040 to 0.014) | no |
| handcrafted - volume | -0.004 (-0.017 to 0.009) | no |
| fm - handcrafted | -0.010 (-0.034 to 0.014) | no |
| fm - clinical | 0.029 (-0.014 to 0.076) | no |
| clinical+fm - clinical | 0.027 (0.005 to 0.054) | yes |
| clinical+fm - clinical+volume | 0.002 (-0.015 to 0.021) | no |
| clinical+handcrafted - clinical | 0.040 (0.005 to 0.076) | yes |
| clinical+fm - clinical+handcrafted | -0.013 (-0.038 to 0.014) | no |

## Permutation test (30 shuffles, 1 CV repeats each)

| Model | Observed C | Noise: mean (95% range) | p (noise this high or higher) |
|---|---|---|---|
| volume | 0.586 | 0.503 (0.476 to 0.531) | 0.032 |
| clinical | 0.542 | 0.504 (0.465 to 0.542) | 0.065 |
| handcrafted | 0.581 | 0.503 (0.480 to 0.533) | 0.032 |
| fm | 0.571 | 0.493 (0.455 to 0.535) | 0.032 |
| clinical+volume | 0.568 | 0.504 (0.465 to 0.547) | 0.032 |
| clinical+handcrafted | 0.582 | 0.508 (0.465 to 0.541) | 0.032 |
| clinical+fm | 0.570 | 0.501 (0.462 to 0.537) | 0.032 |

## Calibration at 24 months

**volume** (mean absolute calibration error 0.060)

| Group | n | events | Predicted | Observed KM (95% CI) |
|---|---|---|---|---|
| 1 | 84 | 79 | 0.269 | 0.286 (0.179 to 0.369) |
| 2 | 84 | 74 | 0.390 | 0.298 (0.214 to 0.405) |
| 3 | 84 | 74 | 0.432 | 0.393 (0.298 to 0.500) |
| 4 | 84 | 72 | 0.453 | 0.592 (0.490 to 0.689) |
| 5 | 84 | 73 | 0.464 | 0.452 (0.345 to 0.560) |

**clinical** (mean absolute calibration error 0.077)

| Group | n | events | Predicted | Observed KM (95% CI) |
|---|---|---|---|---|
| 1 | 84 | 80 | 0.248 | 0.321 (0.214 to 0.417) |
| 2 | 84 | 75 | 0.340 | 0.291 (0.194 to 0.377) |
| 3 | 84 | 70 | 0.402 | 0.524 (0.417 to 0.619) |
| 4 | 84 | 74 | 0.463 | 0.429 (0.321 to 0.530) |
| 5 | 84 | 73 | 0.560 | 0.452 (0.345 to 0.560) |

**fm** (mean absolute calibration error 0.040)

| Group | n | events | Predicted | Observed KM (95% CI) |
|---|---|---|---|---|
| 1 | 84 | 76 | 0.276 | 0.274 (0.167 to 0.369) |
| 2 | 84 | 73 | 0.350 | 0.393 (0.298 to 0.494) |
| 3 | 84 | 75 | 0.401 | 0.440 (0.333 to 0.548) |
| 4 | 84 | 73 | 0.448 | 0.369 (0.274 to 0.476) |
| 5 | 84 | 75 | 0.505 | 0.543 (0.429 to 0.643) |

**clinical+fm** (mean absolute calibration error 0.057)

| Group | n | events | Predicted | Observed KM (95% CI) |
|---|---|---|---|---|
| 1 | 84 | 76 | 0.190 | 0.286 (0.202 to 0.381) |
| 2 | 84 | 78 | 0.316 | 0.369 (0.274 to 0.482) |
| 3 | 84 | 74 | 0.396 | 0.381 (0.274 to 0.476) |
| 4 | 84 | 70 | 0.481 | 0.495 (0.396 to 0.604) |
| 5 | 84 | 74 | 0.597 | 0.488 (0.375 to 0.583) |

## Notes

- Foundation-model features are the authors' released encoder features; their outcome and prediction columns were removed before this analysis.
- PCA, scaling, imputation and the Cox penalty are fitted on training folds only.
- Pre-specified: PCA(10) in the main analysis; 5 and 20 are robustness checks.
- Survival-time source: primary; inconsistent records excluded: no; single-lesion restriction: no.