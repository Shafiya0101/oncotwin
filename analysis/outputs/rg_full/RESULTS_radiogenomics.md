# Multimodal ablation: TCIA NSCLC Radiogenomics (R01 cohort)

116 patients with every data block used, 41 deaths. Overall survival from surgery. Repeated 5-fold CV x 10; 1000 bootstrap resamples; 95% percentile intervals. All models are evaluated on the same patients.
Survival-time source: primary; patients with inconsistent time records excluded: no.

**Small sample: intervals are wide; differences below are not established unless the interval excludes zero.**

## Discrimination (out-of-fold)

| Model | C-index (95% CI) | AUC 24 mo (95% CI) | AUC 36 mo (95% CI) |
|---|---|---|---|
| clinical | 0.653 (0.562 to 0.748) | 0.718 (0.585 to 0.833) | 0.669 (0.538 to 0.792) |
| omics | 0.391 (0.298 to 0.485) | 0.360 (0.234 to 0.500) | 0.370 (0.251 to 0.502) |
| clinical+omics | 0.602 (0.506 to 0.704) | 0.651 (0.504 to 0.789) | 0.612 (0.475 to 0.741) |
| imaging | 0.543 (0.447 to 0.641) | 0.567 (0.441 to 0.692) | 0.537 (0.405 to 0.667) |
| clinical+imaging | 0.638 (0.542 to 0.738) | 0.698 (0.561 to 0.819) | 0.645 (0.506 to 0.765) |
| clinical+imaging+omics | 0.579 (0.479 to 0.680) | 0.622 (0.475 to 0.765) | 0.586 (0.447 to 0.714) |

## Paired C-index differences

| Comparison | Delta C (95% CI) | CI excludes 0 |
|---|---|---|
| clinical+imaging - clinical | -0.015 (-0.049 to 0.016) | no |
| clinical+omics - clinical | -0.051 (-0.088 to -0.016) | yes |
| omics - clinical | -0.263 (-0.382 to -0.140) | yes |
| clinical+imaging+omics - clinical+imaging | -0.059 (-0.102 to -0.025) | yes |
| clinical+imaging+omics - clinical+omics | -0.023 (-0.053 to 0.005) | no |
| clinical+imaging+omics - clinical | -0.074 (-0.123 to -0.032) | yes |

## Permutation test (200 shuffles of the survival outcome)

Whole pipeline re-run on shuffled outcomes: what C-index does pure noise give with THIS data, these features and this many deaths?

| Model | Observed C | Noise: mean (95% range) | p (noise this high or higher) | p (noise this low or lower) |
|---|---|---|---|---|
| clinical | 0.653 | 0.491 (0.360 to 0.628) | 0.005 | 1.000 |
| omics | 0.391 | 0.484 (0.322 to 0.619) | 0.891 | 0.114 |
| clinical+omics | 0.602 | 0.491 (0.361 to 0.616) | 0.055 | 0.950 |
| imaging | 0.543 | 0.488 (0.327 to 0.610) | 0.259 | 0.746 |
| clinical+imaging | 0.638 | 0.490 (0.367 to 0.623) | 0.005 | 1.000 |
| clinical+imaging+omics | 0.579 | 0.489 (0.356 to 0.614) | 0.100 | 0.910 |

## Variable importance (clinical+imaging+omics, permutation on held-out folds)

| Variable | Mean C-index drop | SD over folds |
|---|---|---|
| path_n | 0.0584 | 0.0350 |
| path_t | 0.0339 | 0.0391 |
| age | 0.0112 | 0.0356 |
| oncotwin_sphericity | 0.0038 | 0.0147 |
| oncotwin_surface_area_mm2 | 0.0000 | 0.0000 |
| oncotwin_intensity_skew | 0.0000 | 0.0000 |
| sex | -0.0001 | 0.0139 |
| oncotwin_volume_cm3 | -0.0004 | 0.0030 |
| alk | -0.0007 | 0.0036 |
| histology | -0.0008 | 0.0128 |
| grade | -0.0008 | 0.0286 |
| oncotwin_intensity_std | -0.0012 | 0.0118 |

## Notes

- Signature scores are the mean per-gene z-score over the listed genes (z-scored across patients, NaN expression treated as 0). They are unsupervised (no outcome information) but use all patients' expression.
- Signatures used: ['sig_hypoxia', 'sig_proliferation', 'sig_rsi_placeholder']. Their gene lists are in analysis/signatures.csv: they are PLACEHOLDERS until replaced with the supervisor's lists, and 'rsi_placeholder' is a plain mean of 10 genes, not the published radiosensitivity index formula.