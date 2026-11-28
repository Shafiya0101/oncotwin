# Multimodal ablation: TCIA NSCLC Radiogenomics (R01 cohort)

130 patients with every data block used, 45 deaths. Overall survival from surgery. Repeated 5-fold CV x 10; 1000 bootstrap resamples; 95% percentile intervals. All models are evaluated on the same patients.
Survival-time source: primary; patients with inconsistent time records excluded: no.

**Small sample: intervals are wide; differences below are not established unless the interval excludes zero.**

## Discrimination (out-of-fold)

| Model | C-index (95% CI) | AUC 24 mo (95% CI) | AUC 36 mo (95% CI) |
|---|---|---|---|
| clinical | 0.625 (0.532 to 0.713) | 0.674 (0.550 to 0.794) | 0.641 (0.513 to 0.753) |
| omics | 0.351 (0.272 to 0.444) | 0.329 (0.222 to 0.448) | 0.326 (0.230 to 0.439) |
| clinical+omics | 0.584 (0.493 to 0.673) | 0.632 (0.499 to 0.761) | 0.599 (0.474 to 0.717) |

## Paired C-index differences

| Comparison | Delta C (95% CI) | CI excludes 0 |
|---|---|---|
| clinical+omics - clinical | -0.041 (-0.073 to -0.014) | yes |
| omics - clinical | -0.274 (-0.381 to -0.166) | yes |

## Permutation test (200 shuffles of the survival outcome)

Whole pipeline re-run on shuffled outcomes: what C-index does pure noise give with THIS data, these features and this many deaths?

| Model | Observed C | Noise: mean (95% range) | p (noise this high or higher) | p (noise this low or lower) |
|---|---|---|---|---|
| clinical | 0.625 | 0.500 (0.358 to 0.602) | 0.010 | 0.995 |
| omics | 0.351 | 0.489 (0.332 to 0.591) | 0.960 | 0.045 |
| clinical+omics | 0.584 | 0.505 (0.381 to 0.628) | 0.090 | 0.915 |

## Variable importance (clinical+omics, permutation on held-out folds)

| Variable | Mean C-index drop | SD over folds |
|---|---|---|
| path_t | 0.0563 | 0.0461 |
| path_n | 0.0484 | 0.0525 |
| age | 0.0209 | 0.0222 |
| sex | 0.0204 | 0.0285 |
| histology | 0.0033 | 0.0143 |
| smoking | 0.0032 | 0.0201 |
| grade | -0.0005 | 0.0235 |
| egfr | -0.0050 | 0.0295 |
| alk | -0.0051 | 0.0095 |
| sig_proliferation | -0.0061 | 0.0148 |
| sig_rsi_placeholder | -0.0067 | 0.0104 |
| sig_hypoxia | -0.0070 | 0.0197 |

## Notes

- Signature scores are the mean per-gene z-score over the listed genes (z-scored across patients, NaN expression treated as 0). They are unsupervised (no outcome information) but use all patients' expression.
- Signatures used: ['sig_hypoxia', 'sig_proliferation', 'sig_rsi_placeholder']. Their gene lists are in analysis/signatures.csv: they are PLACEHOLDERS until replaced with the supervisor's lists, and 'rsi_placeholder' is a plain mean of 10 genes, not the published radiosensitivity index formula.