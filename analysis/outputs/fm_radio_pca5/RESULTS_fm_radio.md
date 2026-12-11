# Foundation-model features: radio

116 patients, 41 deaths. Frozen encoder features (released by the authors) -> in-fold standardisation + PCA(5) -> ridge Cox. Repeated 5-fold CV x 10 on frozen splits (splits.csv); 1000 bootstrap resamples; 95% percentile intervals. All models are evaluated on the same patients.

The first 5 principal components explain 57.9% of the feature variance.

## Discrimination (out-of-fold)

| Model | C-index (95% CI) | AUC 24 mo (95% CI) | AUC 36 mo (95% CI) |
|---|---|---|---|
| volume | 0.550 (0.446 to 0.657) | 0.556 (0.399 to 0.705) | 0.564 (0.427 to 0.704) |
| clinical | 0.653 (0.562 to 0.748) | 0.718 (0.585 to 0.833) | 0.669 (0.538 to 0.792) |
| handcrafted | 0.543 (0.447 to 0.641) | 0.567 (0.441 to 0.692) | 0.537 (0.405 to 0.667) |
| fm | 0.632 (0.536 to 0.720) | 0.671 (0.552 to 0.787) | 0.620 (0.492 to 0.739) |
| clinical+volume | 0.652 (0.561 to 0.747) | 0.712 (0.584 to 0.829) | 0.664 (0.534 to 0.786) |
| clinical+handcrafted | 0.638 (0.542 to 0.738) | 0.698 (0.561 to 0.819) | 0.645 (0.506 to 0.765) |
| clinical+fm | 0.662 (0.570 to 0.755) | 0.724 (0.596 to 0.845) | 0.671 (0.538 to 0.788) |
| omics | 0.391 (0.298 to 0.485) | 0.360 (0.234 to 0.500) | 0.370 (0.251 to 0.502) |
| clinical+omics | 0.602 (0.506 to 0.704) | 0.651 (0.504 to 0.789) | 0.612 (0.475 to 0.741) |
| clinical+fm+omics | 0.611 (0.513 to 0.709) | 0.651 (0.514 to 0.791) | 0.602 (0.465 to 0.728) |

## Paired C-index differences

| Comparison | Delta C (95% CI) | CI excludes 0 |
|---|---|---|
| fm - volume | 0.082 (-0.012 to 0.175) | no |
| handcrafted - volume | -0.007 (-0.097 to 0.083) | no |
| fm - handcrafted | 0.089 (0.005 to 0.180) | yes |
| fm - clinical | -0.022 (-0.106 to 0.067) | no |
| clinical+fm - clinical | 0.009 (-0.018 to 0.038) | no |
| clinical+fm - clinical+volume | 0.010 (-0.019 to 0.040) | no |
| clinical+handcrafted - clinical | -0.015 (-0.049 to 0.016) | no |
| clinical+fm - clinical+handcrafted | 0.024 (-0.011 to 0.062) | no |
| clinical+omics - clinical | -0.051 (-0.088 to -0.016) | yes |
| clinical+fm+omics - clinical+fm | -0.051 (-0.090 to -0.016) | yes |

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

**fm** (mean absolute calibration error 0.044)

| Group | n | events | Predicted | Observed KM (95% CI) |
|---|---|---|---|---|
| 1 | 24 | 12 | 0.676 | 0.656 (0.449 to 0.833) |
| 2 | 23 | 11 | 0.766 | 0.811 (0.632 to 0.957) |
| 3 | 23 | 8 | 0.800 | 0.714 (0.510 to 0.900) |
| 4 | 23 | 5 | 0.825 | 0.854 (0.691 to 1.000) |
| 5 | 23 | 5 | 0.869 | 0.913 (0.783 to 1.000) |

**clinical+fm** (mean absolute calibration error 0.079)

| Group | n | events | Predicted | Observed KM (95% CI) |
|---|---|---|---|---|
| 1 | 24 | 15 | 0.741 | 0.559 (0.334 to 0.759) |
| 2 | 23 | 11 | 0.782 | 0.818 (0.636 to 0.957) |
| 3 | 23 | 5 | 0.796 | 0.902 (0.773 to 1.000) |
| 4 | 23 | 6 | 0.804 | 0.822 (0.682 to 0.957) |
| 5 | 23 | 4 | 0.819 | 0.865 (0.729 to 1.000) |

## Notes

- Foundation-model features are the authors' released encoder features; their outcome and prediction columns were removed before this analysis.
- PCA, scaling, imputation and the Cox penalty are fitted on training folds only.
- Pre-specified: PCA(5) in the main analysis; 5 and 20 are robustness checks.
- Survival-time source: primary; inconsistent records excluded: no; single-lesion restriction: no.