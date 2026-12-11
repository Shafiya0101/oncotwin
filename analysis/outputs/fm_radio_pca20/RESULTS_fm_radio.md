# Foundation-model features: radio

116 patients, 41 deaths. Frozen encoder features (released by the authors) -> in-fold standardisation + PCA(20) -> ridge Cox. Repeated 5-fold CV x 10 on frozen splits (splits.csv); 1000 bootstrap resamples; 95% percentile intervals. All models are evaluated on the same patients.

The first 20 principal components explain 82.1% of the feature variance.

## Discrimination (out-of-fold)

| Model | C-index (95% CI) | AUC 24 mo (95% CI) | AUC 36 mo (95% CI) |
|---|---|---|---|
| volume | 0.550 (0.446 to 0.657) | 0.556 (0.399 to 0.705) | 0.564 (0.427 to 0.704) |
| clinical | 0.653 (0.562 to 0.748) | 0.718 (0.585 to 0.833) | 0.669 (0.538 to 0.792) |
| handcrafted | 0.543 (0.447 to 0.641) | 0.567 (0.441 to 0.692) | 0.537 (0.405 to 0.667) |
| fm | 0.603 (0.517 to 0.681) | 0.661 (0.547 to 0.764) | 0.614 (0.479 to 0.733) |
| clinical+volume | 0.652 (0.561 to 0.747) | 0.712 (0.584 to 0.829) | 0.664 (0.534 to 0.786) |
| clinical+handcrafted | 0.638 (0.542 to 0.738) | 0.698 (0.561 to 0.819) | 0.645 (0.506 to 0.765) |
| clinical+fm | 0.656 (0.567 to 0.749) | 0.720 (0.599 to 0.829) | 0.653 (0.523 to 0.774) |
| omics | 0.391 (0.298 to 0.485) | 0.360 (0.234 to 0.500) | 0.370 (0.251 to 0.502) |
| clinical+omics | 0.602 (0.506 to 0.704) | 0.651 (0.504 to 0.789) | 0.612 (0.475 to 0.741) |
| clinical+fm+omics | 0.628 (0.532 to 0.723) | 0.682 (0.556 to 0.807) | 0.614 (0.477 to 0.737) |

## Paired C-index differences

| Comparison | Delta C (95% CI) | CI excludes 0 |
|---|---|---|
| fm - volume | 0.053 (-0.057 to 0.157) | no |
| handcrafted - volume | -0.007 (-0.097 to 0.083) | no |
| fm - handcrafted | 0.060 (-0.045 to 0.161) | no |
| fm - clinical | -0.050 (-0.148 to 0.046) | no |
| clinical+fm - clinical | 0.003 (-0.048 to 0.050) | no |
| clinical+fm - clinical+volume | 0.004 (-0.045 to 0.049) | no |
| clinical+handcrafted - clinical | -0.015 (-0.049 to 0.016) | no |
| clinical+fm - clinical+handcrafted | 0.018 (-0.037 to 0.066) | no |
| clinical+omics - clinical | -0.051 (-0.088 to -0.016) | yes |
| clinical+fm+omics - clinical+fm | -0.028 (-0.055 to -0.000) | yes |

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

**fm** (mean absolute calibration error 0.084)

| Group | n | events | Predicted | Observed KM (95% CI) |
|---|---|---|---|---|
| 1 | 24 | 9 | 0.620 | 0.774 (0.609 to 0.917) |
| 2 | 23 | 12 | 0.763 | 0.641 (0.463 to 0.826) |
| 3 | 23 | 11 | 0.819 | 0.731 (0.551 to 0.913) |
| 4 | 23 | 5 | 0.853 | 0.857 (0.690 to 1.000) |
| 5 | 23 | 4 | 0.906 | 0.952 (0.850 to 1.000) |

**clinical+fm** (mean absolute calibration error 0.042)

| Group | n | events | Predicted | Observed KM (95% CI) |
|---|---|---|---|---|
| 1 | 24 | 13 | 0.657 | 0.653 (0.436 to 0.833) |
| 2 | 23 | 10 | 0.766 | 0.776 (0.604 to 0.913) |
| 3 | 23 | 9 | 0.803 | 0.728 (0.522 to 0.911) |
| 4 | 23 | 4 | 0.832 | 0.863 (0.723 to 0.979) |
| 5 | 23 | 5 | 0.859 | 0.950 (0.821 to 1.000) |

## Notes

- Foundation-model features are the authors' released encoder features; their outcome and prediction columns were removed before this analysis.
- PCA, scaling, imputation and the Cox penalty are fitted on training folds only.
- Pre-specified: PCA(20) in the main analysis; 5 and 20 are robustness checks.
- Survival-time source: primary; inconsistent records excluded: no; single-lesion restriction: no.