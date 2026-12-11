# Foundation-model features: lung1

420 patients, 372 deaths. Frozen encoder features (released by the authors) -> in-fold standardisation + PCA(20) -> ridge Cox. Repeated 5-fold CV x 10 on frozen splits (splits.csv); 1000 bootstrap resamples; 95% percentile intervals. All models are evaluated on the same patients.

The first 20 principal components explain 77.7% of the feature variance.

## Discrimination (out-of-fold)

| Model | C-index (95% CI) | AUC 12 mo (95% CI) | AUC 24 mo (95% CI) | AUC 36 mo (95% CI) |
|---|---|---|---|---|
| volume | 0.586 (0.553 to 0.618) | 0.631 (0.573 to 0.685) | 0.638 (0.582 to 0.690) | 0.645 (0.586 to 0.700) |
| clinical | 0.542 (0.508 to 0.572) | 0.541 (0.473 to 0.598) | 0.567 (0.509 to 0.621) | 0.571 (0.511 to 0.628) |
| handcrafted | 0.581 (0.550 to 0.611) | 0.641 (0.583 to 0.695) | 0.632 (0.578 to 0.685) | 0.645 (0.586 to 0.699) |
| fm | 0.562 (0.531 to 0.594) | 0.630 (0.576 to 0.690) | 0.592 (0.542 to 0.650) | 0.567 (0.507 to 0.626) |
| clinical+volume | 0.568 (0.534 to 0.600) | 0.589 (0.525 to 0.646) | 0.603 (0.548 to 0.655) | 0.605 (0.549 to 0.660) |
| clinical+handcrafted | 0.582 (0.550 to 0.611) | 0.629 (0.567 to 0.686) | 0.627 (0.567 to 0.679) | 0.646 (0.590 to 0.699) |
| clinical+fm | 0.562 (0.529 to 0.594) | 0.599 (0.536 to 0.660) | 0.596 (0.541 to 0.649) | 0.575 (0.516 to 0.633) |

## Paired C-index differences

| Comparison | Delta C (95% CI) | CI excludes 0 |
|---|---|---|
| fm - volume | -0.024 (-0.054 to 0.009) | no |
| handcrafted - volume | -0.004 (-0.017 to 0.009) | no |
| fm - handcrafted | -0.019 (-0.048 to 0.010) | no |
| fm - clinical | 0.020 (-0.020 to 0.064) | no |
| clinical+fm - clinical | 0.020 (-0.004 to 0.047) | no |
| clinical+fm - clinical+volume | -0.006 (-0.025 to 0.016) | no |
| clinical+handcrafted - clinical | 0.040 (0.005 to 0.076) | yes |
| clinical+fm - clinical+handcrafted | -0.020 (-0.047 to 0.008) | no |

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

**fm** (mean absolute calibration error 0.026)

| Group | n | events | Predicted | Observed KM (95% CI) |
|---|---|---|---|---|
| 1 | 84 | 78 | 0.271 | 0.321 (0.226 to 0.429) |
| 2 | 84 | 73 | 0.364 | 0.393 (0.286 to 0.512) |
| 3 | 84 | 73 | 0.408 | 0.369 (0.262 to 0.476) |
| 4 | 84 | 75 | 0.448 | 0.435 (0.328 to 0.550) |
| 5 | 84 | 73 | 0.499 | 0.500 (0.405 to 0.595) |

**clinical+fm** (mean absolute calibration error 0.037)

| Group | n | events | Predicted | Observed KM (95% CI) |
|---|---|---|---|---|
| 1 | 84 | 77 | 0.207 | 0.310 (0.214 to 0.417) |
| 2 | 84 | 78 | 0.330 | 0.321 (0.214 to 0.417) |
| 3 | 84 | 72 | 0.401 | 0.387 (0.286 to 0.494) |
| 4 | 84 | 73 | 0.467 | 0.476 (0.369 to 0.583) |
| 5 | 84 | 72 | 0.578 | 0.524 (0.429 to 0.625) |

## Notes

- Foundation-model features are the authors' released encoder features; their outcome and prediction columns were removed before this analysis.
- PCA, scaling, imputation and the Cox penalty are fitted on training folds only.
- Pre-specified: PCA(20) in the main analysis; 5 and 20 are robustness checks.
- Survival-time source: primary; inconsistent records excluded: no; single-lesion restriction: no.