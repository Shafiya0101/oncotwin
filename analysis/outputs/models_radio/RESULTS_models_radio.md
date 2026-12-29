# Tree and ensemble survival models: radio

116 patients, 41 deaths. Same patients, frozen splits (10 repeats of 5-fold CV) and paired bootstrap (1000 resamples) as the ridge Cox results. Preprocessing (imputation, scaling, correlation filter, PCA) is fitted on training folds only.

## Hyper-parameters (fixed in advance)

- **Survival tree**: SurvivalTree; max_depth in {2,3,4} x min_samples_leaf in {10,20,40} chosen by inner 3-fold C-index
- **Random survival forest**: RandomSurvivalForest; 300 trees, min_samples_leaf=15, max_features='sqrt'
- **Extra survival trees**: ExtraSurvivalTrees; 300 trees, min_samples_leaf=15, max_features='sqrt'
- **Gradient-boosted survival**: GradientBoostingSurvivalAnalysis; 150 trees, learning_rate=0.05, max_depth=2, subsample=0.7

## Discrimination (out-of-fold)

| Model | C-index (95% CI) | AUC 24 mo | AUC 36 mo |
|---|---|---|---|
| Ridge Cox / volume | 0.550 (0.446 to 0.657) | 0.556 (0.399 to 0.705) | 0.564 (0.427 to 0.704) |
| Ridge Cox / clinical | 0.653 (0.562 to 0.748) | 0.718 (0.585 to 0.833) | 0.669 (0.538 to 0.792) |
| Ridge Cox / fm | 0.636 (0.551 to 0.719) | 0.708 (0.598 to 0.808) | 0.640 (0.511 to 0.763) |
| Ridge Cox / clinical+volume | 0.652 (0.561 to 0.747) | 0.712 (0.584 to 0.829) | 0.664 (0.534 to 0.786) |
| Ridge Cox / clinical+fm | 0.667 (0.577 to 0.762) | 0.740 (0.615 to 0.852) | 0.666 (0.535 to 0.786) |
| Survival tree / volume | 0.524 (0.423 to 0.630) | 0.569 (0.428 to 0.706) | 0.517 (0.379 to 0.658) |
| Survival tree / clinical | 0.576 (0.487 to 0.668) | 0.614 (0.477 to 0.756) | 0.584 (0.458 to 0.703) |
| Survival tree / fm | 0.541 (0.441 to 0.630) | 0.585 (0.448 to 0.713) | 0.518 (0.381 to 0.647) |
| Survival tree / clinical+volume | 0.550 (0.458 to 0.647) | 0.583 (0.445 to 0.725) | 0.559 (0.432 to 0.686) |
| Survival tree / clinical+fm | 0.508 (0.413 to 0.600) | 0.556 (0.412 to 0.682) | 0.496 (0.353 to 0.636) |
| Random survival forest / volume | 0.527 (0.424 to 0.637) | 0.567 (0.419 to 0.706) | 0.540 (0.401 to 0.689) |
| Random survival forest / clinical | 0.593 (0.503 to 0.674) | 0.655 (0.530 to 0.768) | 0.607 (0.489 to 0.720) |
| Random survival forest / fm | 0.601 (0.513 to 0.687) | 0.660 (0.530 to 0.769) | 0.581 (0.449 to 0.709) |
| Random survival forest / clinical+volume | 0.611 (0.521 to 0.697) | 0.669 (0.544 to 0.788) | 0.633 (0.512 to 0.751) |
| Random survival forest / clinical+fm | 0.647 (0.558 to 0.724) | 0.730 (0.613 to 0.832) | 0.639 (0.511 to 0.760) |
| Extra survival trees / volume | 0.579 (0.474 to 0.687) | 0.606 (0.459 to 0.743) | 0.588 (0.452 to 0.734) |
| Extra survival trees / clinical | 0.536 (0.449 to 0.624) | 0.579 (0.449 to 0.698) | 0.537 (0.410 to 0.653) |
| Extra survival trees / fm | 0.637 (0.551 to 0.726) | 0.709 (0.589 to 0.822) | 0.628 (0.498 to 0.756) |
| Extra survival trees / clinical+volume | 0.545 (0.455 to 0.635) | 0.594 (0.467 to 0.716) | 0.553 (0.429 to 0.669) |
| Extra survival trees / clinical+fm | 0.590 (0.502 to 0.676) | 0.662 (0.542 to 0.781) | 0.592 (0.462 to 0.711) |
| Gradient-boosted survival / volume | 0.445 (0.349 to 0.537) | 0.454 (0.305 to 0.595) | 0.429 (0.294 to 0.560) |
| Gradient-boosted survival / clinical | 0.613 (0.528 to 0.706) | 0.671 (0.537 to 0.791) | 0.620 (0.494 to 0.744) |
| Gradient-boosted survival / fm | 0.571 (0.477 to 0.659) | 0.616 (0.492 to 0.730) | 0.551 (0.413 to 0.688) |
| Gradient-boosted survival / clinical+volume | 0.610 (0.520 to 0.703) | 0.671 (0.543 to 0.792) | 0.605 (0.479 to 0.736) |
| Gradient-boosted survival / clinical+fm | 0.609 (0.516 to 0.701) | 0.670 (0.539 to 0.786) | 0.591 (0.458 to 0.719) |

## Paired C-index differences (positive = first model better)

| Comparison | Delta C (95% CI) | CI excludes 0 |
|---|---|---|
| tree / volume - cox / volume | -0.026 (-0.100 to +0.052) | no |
| tree / clinical - cox / clinical | -0.077 (-0.176 to +0.011) | no |
| tree / fm - cox / fm | -0.095 (-0.155 to -0.037) | yes |
| tree / clinical+volume - cox / clinical+volume | -0.102 (-0.188 to -0.023) | yes |
| tree / clinical+fm - cox / clinical+fm | -0.159 (-0.228 to -0.091) | yes |
| rsf / volume - cox / volume | -0.023 (-0.086 to +0.051) | no |
| rsf / clinical - cox / clinical | -0.061 (-0.169 to +0.041) | no |
| rsf / fm - cox / fm | -0.035 (-0.072 to -0.002) | yes |
| rsf / clinical+volume - cox / clinical+volume | -0.041 (-0.123 to +0.034) | no |
| rsf / clinical+fm - cox / clinical+fm | -0.019 (-0.091 to +0.046) | no |
| est / volume - cox / volume | +0.030 (-0.037 to +0.105) | no |
| est / clinical - cox / clinical | -0.117 (-0.213 to -0.035) | yes |
| est / fm - cox / fm | +0.001 (-0.043 to +0.049) | no |
| est / clinical+volume - cox / clinical+volume | -0.107 (-0.198 to -0.024) | yes |
| est / clinical+fm - cox / clinical+fm | -0.076 (-0.149 to -0.007) | yes |
| gbsa / volume - cox / volume | -0.105 (-0.217 to +0.006) | no |
| gbsa / clinical - cox / clinical | -0.040 (-0.089 to +0.004) | no |
| gbsa / fm - cox / fm | -0.065 (-0.109 to -0.021) | yes |
| gbsa / clinical+volume - cox / clinical+volume | -0.042 (-0.105 to +0.012) | no |
| gbsa / clinical+fm - cox / clinical+fm | -0.058 (-0.106 to -0.010) | yes |
| tree / fm - cox / volume | -0.009 (-0.108 to +0.090) | no |
| rsf / fm - cox / volume | +0.051 (-0.056 to +0.153) | no |
| est / fm - cox / volume | +0.087 (-0.012 to +0.183) | no |
| gbsa / fm - cox / volume | +0.021 (-0.081 to +0.122) | no |

## Calibration at 24 months (mean absolute error, 5 risk groups)

| Model | Error |
|---|---|
| Ridge Cox / volume | 0.096 |
| Ridge Cox / fm | 0.079 |
| Ridge Cox / clinical+volume | 0.060 |
| Ridge Cox / clinical+fm | 0.099 |
| Survival tree / volume | 0.123 |
| Survival tree / fm | 0.078 |
| Survival tree / clinical+volume | 0.091 |
| Survival tree / clinical+fm | 0.070 |
| Random survival forest / volume | 0.092 |
| Random survival forest / fm | 0.065 |
| Random survival forest / clinical+volume | 0.066 |
| Random survival forest / clinical+fm | 0.073 |
| Extra survival trees / volume | 0.165 |
| Extra survival trees / fm | 0.027 |
| Extra survival trees / clinical+volume | 0.067 |
| Extra survival trees / clinical+fm | 0.029 |
| Gradient-boosted survival / volume | 0.124 |
| Gradient-boosted survival / fm | 0.070 |
| Gradient-boosted survival / clinical+volume | 0.043 |
| Gradient-boosted survival / clinical+fm | 0.040 |

## Decision-tree settings chosen in the inner CV

- tree|volume: depth {2: 42, 3: 7, 4: 1}; min leaf {20: 28, 10: 21, 40: 1}
- tree|clinical: depth {2: 40, 3: 7, 4: 3}; min leaf {20: 31, 10: 19}
- tree|fm: depth {2: 30, 4: 10, 3: 10}; min leaf {10: 27, 20: 14, 40: 9}
- tree|clinical+volume: depth {2: 38, 3: 7, 4: 5}; min leaf {20: 25, 10: 22, 40: 3}
- tree|clinical+fm: depth {2: 22, 3: 17, 4: 11}; min leaf {10: 35, 20: 8, 40: 7}

## Notes

- A model is only called better when the paired interval excludes zero.
- Tree-model hyper-parameters were not tuned on the outcome (except the single tree), so a better-tuned forest could do somewhat better.
- Ridge Cox predictions are read from analysis/outputs/fm_<cohort>/oof_predictions.csv (same splits).