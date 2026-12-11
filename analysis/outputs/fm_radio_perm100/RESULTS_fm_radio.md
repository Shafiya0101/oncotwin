# Foundation-model features: radio

116 patients, 41 deaths. Frozen encoder features (released by the authors) -> in-fold standardisation + PCA(10) -> ridge Cox. Repeated 5-fold CV x 10 on frozen splits (splits.csv); 1000 bootstrap resamples; 95% percentile intervals. All models are evaluated on the same patients.

The first 10 principal components explain 73.3% of the feature variance.

## Discrimination (out-of-fold)

| Model | C-index (95% CI) | AUC 24 mo (95% CI) | AUC 36 mo (95% CI) |
|---|---|---|---|
| volume | 0.550 (0.446 to 0.657) | 0.556 (0.399 to 0.705) | 0.564 (0.427 to 0.704) |
| clinical | 0.653 (0.562 to 0.748) | 0.718 (0.585 to 0.833) | 0.669 (0.538 to 0.792) |
| handcrafted | 0.543 (0.447 to 0.641) | 0.567 (0.441 to 0.692) | 0.537 (0.405 to 0.667) |
| fm | 0.636 (0.551 to 0.719) | 0.708 (0.598 to 0.808) | 0.640 (0.511 to 0.763) |
| clinical+volume | 0.652 (0.561 to 0.747) | 0.712 (0.584 to 0.829) | 0.664 (0.534 to 0.786) |
| clinical+handcrafted | 0.638 (0.542 to 0.738) | 0.698 (0.561 to 0.819) | 0.645 (0.506 to 0.765) |
| clinical+fm | 0.667 (0.577 to 0.762) | 0.740 (0.615 to 0.852) | 0.666 (0.535 to 0.786) |
| omics | 0.391 (0.298 to 0.485) | 0.360 (0.234 to 0.500) | 0.370 (0.251 to 0.502) |
| clinical+omics | 0.602 (0.506 to 0.704) | 0.651 (0.504 to 0.789) | 0.612 (0.475 to 0.741) |
| clinical+fm+omics | 0.634 (0.541 to 0.732) | 0.690 (0.554 to 0.814) | 0.619 (0.487 to 0.747) |

## Paired C-index differences

| Comparison | Delta C (95% CI) | CI excludes 0 |
|---|---|---|
| fm - volume | 0.087 (-0.015 to 0.185) | no |
| handcrafted - volume | -0.007 (-0.097 to 0.083) | no |
| fm - handcrafted | 0.094 (-0.000 to 0.189) | no |
| fm - clinical | -0.017 (-0.106 to 0.074) | no |
| clinical+fm - clinical | 0.014 (-0.020 to 0.050) | no |
| clinical+fm - clinical+volume | 0.015 (-0.021 to 0.050) | no |
| clinical+handcrafted - clinical | -0.015 (-0.049 to 0.016) | no |
| clinical+fm - clinical+handcrafted | 0.029 (-0.014 to 0.072) | no |
| clinical+omics - clinical | -0.051 (-0.088 to -0.016) | yes |
| clinical+fm+omics - clinical+fm | -0.033 (-0.065 to -0.002) | yes |

## Permutation test (100 shuffles, 2 CV repeats each)

| Model | Observed C | Noise: mean (95% range) | p (noise this high or higher) |
|---|---|---|---|
| volume | 0.550 | 0.496 (0.377 to 0.607) | 0.198 |
| clinical | 0.653 | 0.492 (0.364 to 0.634) | 0.020 |
| handcrafted | 0.543 | 0.489 (0.354 to 0.628) | 0.218 |
| fm | 0.636 | 0.494 (0.388 to 0.590) | 0.010 |
| clinical+volume | 0.652 | 0.490 (0.363 to 0.629) | 0.010 |
| clinical+handcrafted | 0.638 | 0.490 (0.343 to 0.629) | 0.030 |
| clinical+fm | 0.667 | 0.490 (0.368 to 0.621) | 0.010 |
| omics | 0.391 | 0.497 (0.354 to 0.626) | 0.941 |
| clinical+omics | 0.602 | 0.493 (0.361 to 0.619) | 0.059 |
| clinical+fm+omics | 0.634 | 0.492 (0.368 to 0.612) | 0.020 |

## Calibration at 24 months

**volume** (mean absolute calibration error 0.096)

| Group | n | events | Predicted | Observed KM (95% CI) |
|---|---|---|---|---|
| 1 | 24 | 12 | 0.768 | 0.861 (0.705 to 1.000) |
| 2 | 23 | 8 | 0.789 | 0.909 (0.773 to 1.000) |
| 3 | 23 | 7 | 0.792 | 0.818 (0.652 to 0.957) |
| 4 | 23 | 5 | 0.797 | 0.762 (0.560 to 0.926) |
| 5 | 23 | 9 | 0.803 | 0.597 (0.405 to 0.804) |

**clinical** (mean absolute calibration error 0.067)

| Group | n | events | Predicted | Observed KM (95% CI) |
|---|---|---|---|---|
| 1 | 24 | 15 | 0.739 | 0.591 (0.364 to 0.805) |
| 2 | 23 | 11 | 0.786 | 0.773 (0.591 to 0.951) |
| 3 | 23 | 5 | 0.797 | 0.859 (0.694 to 1.000) |
| 4 | 23 | 5 | 0.804 | 0.911 (0.777 to 1.000) |
| 5 | 23 | 5 | 0.817 | 0.820 (0.646 to 0.957) |

**fm** (mean absolute calibration error 0.079)

| Group | n | events | Predicted | Observed KM (95% CI) |
|---|---|---|---|---|
| 1 | 24 | 10 | 0.655 | 0.741 (0.536 to 0.914) |
| 2 | 23 | 12 | 0.759 | 0.572 (0.338 to 0.766) |
| 3 | 23 | 8 | 0.804 | 0.820 (0.663 to 0.956) |
| 4 | 23 | 7 | 0.836 | 0.864 (0.727 to 1.000) |
| 5 | 23 | 4 | 0.877 | 0.952 (0.842 to 1.000) |

**clinical+fm** (mean absolute calibration error 0.099)

| Group | n | events | Predicted | Observed KM (95% CI) |
|---|---|---|---|---|
| 1 | 24 | 16 | 0.711 | 0.524 (0.289 to 0.714) |
| 2 | 23 | 10 | 0.781 | 0.820 (0.645 to 0.957) |
| 3 | 23 | 4 | 0.797 | 0.907 (0.768 to 1.000) |
| 4 | 23 | 8 | 0.813 | 0.776 (0.609 to 0.913) |
| 5 | 23 | 3 | 0.832 | 0.952 (0.850 to 1.000) |

## Notes

- Foundation-model features are the authors' released encoder features; their outcome and prediction columns were removed before this analysis.
- PCA, scaling, imputation and the Cox penalty are fitted on training folds only.
- Pre-specified: PCA(10) in the main analysis; 5 and 20 are robustness checks.
- Survival-time source: primary; inconsistent records excluded: no; single-lesion restriction: no.