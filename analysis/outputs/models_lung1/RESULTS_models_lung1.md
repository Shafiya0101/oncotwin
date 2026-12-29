# Tree and ensemble survival models: lung1

420 patients, 372 deaths. Same patients, frozen splits (10 repeats of 5-fold CV) and paired bootstrap (1000 resamples) as the ridge Cox results. Preprocessing (imputation, scaling, correlation filter, PCA) is fitted on training folds only.

## Hyper-parameters (fixed in advance)

- **Survival tree**: SurvivalTree; max_depth in {2,3,4} x min_samples_leaf in {10,20,40} chosen by inner 3-fold C-index
- **Random survival forest**: RandomSurvivalForest; 300 trees, min_samples_leaf=15, max_features='sqrt'
- **Extra survival trees**: ExtraSurvivalTrees; 300 trees, min_samples_leaf=15, max_features='sqrt'
- **Gradient-boosted survival**: GradientBoostingSurvivalAnalysis; 150 trees, learning_rate=0.05, max_depth=2, subsample=0.7

## Discrimination (out-of-fold)

| Model | C-index (95% CI) | AUC 12 mo | AUC 24 mo | AUC 36 mo |
|---|---|---|---|---|
| Ridge Cox / volume | 0.586 (0.553 to 0.618) | 0.631 (0.573 to 0.685) | 0.638 (0.582 to 0.690) | 0.645 (0.586 to 0.700) |
| Ridge Cox / clinical | 0.542 (0.509 to 0.572) | 0.540 (0.474 to 0.599) | 0.566 (0.508 to 0.620) | 0.571 (0.512 to 0.629) |
| Ridge Cox / fm | 0.571 (0.540 to 0.605) | 0.652 (0.597 to 0.706) | 0.600 (0.548 to 0.657) | 0.585 (0.528 to 0.649) |
| Ridge Cox / clinical+volume | 0.570 (0.535 to 0.602) | 0.590 (0.526 to 0.647) | 0.605 (0.551 to 0.657) | 0.609 (0.553 to 0.663) |
| Ridge Cox / clinical+fm | 0.568 (0.535 to 0.599) | 0.616 (0.553 to 0.676) | 0.601 (0.547 to 0.655) | 0.590 (0.534 to 0.647) |
| Survival tree / volume | 0.571 (0.537 to 0.604) | 0.610 (0.546 to 0.666) | 0.631 (0.577 to 0.685) | 0.632 (0.574 to 0.685) |
| Survival tree / clinical | 0.558 (0.526 to 0.591) | 0.580 (0.522 to 0.637) | 0.584 (0.531 to 0.640) | 0.585 (0.529 to 0.642) |
| Survival tree / fm | 0.558 (0.525 to 0.592) | 0.604 (0.549 to 0.658) | 0.588 (0.532 to 0.648) | 0.586 (0.525 to 0.649) |
| Survival tree / clinical+volume | 0.572 (0.541 to 0.603) | 0.607 (0.545 to 0.664) | 0.601 (0.547 to 0.656) | 0.605 (0.550 to 0.659) |
| Survival tree / clinical+fm | 0.557 (0.526 to 0.588) | 0.603 (0.548 to 0.660) | 0.577 (0.520 to 0.632) | 0.561 (0.504 to 0.616) |
| Random survival forest / volume | 0.576 (0.543 to 0.607) | 0.619 (0.561 to 0.671) | 0.638 (0.585 to 0.690) | 0.630 (0.575 to 0.686) |
| Random survival forest / clinical | 0.551 (0.520 to 0.581) | 0.564 (0.503 to 0.619) | 0.562 (0.503 to 0.615) | 0.571 (0.512 to 0.629) |
| Random survival forest / fm | 0.575 (0.544 to 0.609) | 0.641 (0.587 to 0.697) | 0.614 (0.561 to 0.672) | 0.605 (0.545 to 0.664) |
| Random survival forest / clinical+volume | 0.584 (0.553 to 0.615) | 0.617 (0.556 to 0.672) | 0.624 (0.568 to 0.675) | 0.633 (0.578 to 0.690) |
| Random survival forest / clinical+fm | 0.585 (0.555 to 0.614) | 0.647 (0.589 to 0.702) | 0.617 (0.562 to 0.670) | 0.617 (0.560 to 0.674) |
| Extra survival trees / volume | 0.579 (0.546 to 0.611) | 0.621 (0.561 to 0.673) | 0.634 (0.580 to 0.688) | 0.638 (0.581 to 0.693) |
| Extra survival trees / clinical | 0.538 (0.506 to 0.568) | 0.539 (0.473 to 0.596) | 0.558 (0.505 to 0.614) | 0.564 (0.505 to 0.622) |
| Extra survival trees / fm | 0.581 (0.548 to 0.614) | 0.648 (0.589 to 0.704) | 0.625 (0.573 to 0.681) | 0.614 (0.553 to 0.674) |
| Extra survival trees / clinical+volume | 0.555 (0.523 to 0.585) | 0.567 (0.504 to 0.621) | 0.585 (0.531 to 0.643) | 0.590 (0.532 to 0.647) |
| Extra survival trees / clinical+fm | 0.555 (0.523 to 0.585) | 0.574 (0.509 to 0.631) | 0.586 (0.531 to 0.644) | 0.588 (0.528 to 0.645) |
| Gradient-boosted survival / volume | 0.560 (0.525 to 0.592) | 0.601 (0.542 to 0.658) | 0.617 (0.561 to 0.668) | 0.612 (0.552 to 0.666) |
| Gradient-boosted survival / clinical | 0.572 (0.541 to 0.603) | 0.600 (0.541 to 0.657) | 0.604 (0.552 to 0.656) | 0.612 (0.556 to 0.668) |
| Gradient-boosted survival / fm | 0.572 (0.540 to 0.604) | 0.641 (0.583 to 0.695) | 0.605 (0.550 to 0.663) | 0.600 (0.539 to 0.662) |
| Gradient-boosted survival / clinical+volume | 0.584 (0.553 to 0.614) | 0.626 (0.567 to 0.679) | 0.634 (0.580 to 0.685) | 0.635 (0.581 to 0.689) |
| Gradient-boosted survival / clinical+fm | 0.588 (0.558 to 0.618) | 0.662 (0.607 to 0.718) | 0.618 (0.559 to 0.674) | 0.620 (0.566 to 0.676) |

## Paired C-index differences (positive = first model better)

| Comparison | Delta C (95% CI) | CI excludes 0 |
|---|---|---|
| tree / volume - cox / volume | -0.014 (-0.032 to +0.003) | no |
| tree / clinical - cox / clinical | +0.016 (-0.016 to +0.049) | no |
| tree / fm - cox / fm | -0.013 (-0.038 to +0.013) | no |
| tree / clinical+volume - cox / clinical+volume | +0.002 (-0.027 to +0.032) | no |
| tree / clinical+fm - cox / clinical+fm | -0.011 (-0.044 to +0.017) | no |
| rsf / volume - cox / volume | -0.010 (-0.038 to +0.020) | no |
| rsf / clinical - cox / clinical | +0.010 (-0.011 to +0.029) | no |
| rsf / fm - cox / fm | +0.004 (-0.016 to +0.023) | no |
| rsf / clinical+volume - cox / clinical+volume | +0.014 (-0.005 to +0.037) | no |
| rsf / clinical+fm - cox / clinical+fm | +0.017 (-0.005 to +0.037) | no |
| est / volume - cox / volume | -0.007 (-0.016 to +0.004) | no |
| est / clinical - cox / clinical | -0.003 (-0.022 to +0.020) | no |
| est / fm - cox / fm | +0.010 (-0.005 to +0.023) | no |
| est / clinical+volume - cox / clinical+volume | -0.014 (-0.037 to +0.011) | no |
| est / clinical+fm - cox / clinical+fm | -0.013 (-0.036 to +0.012) | no |
| gbsa / volume - cox / volume | -0.026 (-0.055 to +0.005) | no |
| gbsa / clinical - cox / clinical | +0.030 (+0.001 to +0.059) | yes |
| gbsa / fm - cox / fm | +0.001 (-0.021 to +0.022) | no |
| gbsa / clinical+volume - cox / clinical+volume | +0.015 (-0.013 to +0.041) | no |
| gbsa / clinical+fm - cox / clinical+fm | +0.020 (-0.005 to +0.045) | no |
| tree / fm - cox / volume | -0.027 (-0.058 to +0.004) | no |
| rsf / fm - cox / volume | -0.011 (-0.037 to +0.018) | no |
| est / fm - cox / volume | -0.005 (-0.029 to +0.022) | no |
| gbsa / fm - cox / volume | -0.014 (-0.044 to +0.018) | no |

## Calibration at 24 months (mean absolute error, 5 risk groups)

| Model | Error |
|---|---|
| Ridge Cox / volume | 0.060 |
| Ridge Cox / fm | 0.040 |
| Ridge Cox / clinical+volume | 0.039 |
| Ridge Cox / clinical+fm | 0.058 |
| Survival tree / volume | 0.021 |
| Survival tree / fm | 0.037 |
| Survival tree / clinical+volume | 0.042 |
| Survival tree / clinical+fm | 0.040 |
| Random survival forest / volume | 0.057 |
| Random survival forest / fm | 0.037 |
| Random survival forest / clinical+volume | 0.043 |
| Random survival forest / clinical+fm | 0.032 |
| Extra survival trees / volume | 0.065 |
| Extra survival trees / fm | 0.079 |
| Extra survival trees / clinical+volume | 0.034 |
| Extra survival trees / clinical+fm | 0.039 |
| Gradient-boosted survival / volume | 0.051 |
| Gradient-boosted survival / fm | 0.037 |
| Gradient-boosted survival / clinical+volume | 0.072 |
| Gradient-boosted survival / clinical+fm | 0.040 |

## Decision-tree settings chosen in the inner CV

- tree|volume: depth {2: 18, 4: 18, 3: 14}; min leaf {40: 21, 20: 15, 10: 14}
- tree|clinical: depth {4: 19, 3: 17, 2: 14}; min leaf {10: 21, 40: 15, 20: 14}
- tree|fm: depth {4: 20, 3: 18, 2: 12}; min leaf {40: 23, 10: 14, 20: 13}
- tree|clinical+volume: depth {4: 21, 3: 17, 2: 12}; min leaf {20: 24, 40: 15, 10: 11}
- tree|clinical+fm: depth {3: 23, 2: 14, 4: 13}; min leaf {40: 23, 20: 14, 10: 13}

## Notes

- A model is only called better when the paired interval excludes zero.
- Tree-model hyper-parameters were not tuned on the outcome (except the single tree), so a better-tuned forest could do somewhat better.
- Ridge Cox predictions are read from analysis/outputs/fm_<cohort>/oof_predictions.csv (same splits).