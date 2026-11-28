# Multimodal ablation: TCIA NSCLC Radiogenomics (R01 cohort)

129 patients with every data block used, 44 deaths. Overall survival from surgery. Repeated 5-fold CV x 10; 1000 bootstrap resamples; 95% percentile intervals. All models are evaluated on the same patients.
Survival-time source: dates; patients with inconsistent time records excluded: no.

**Small sample: intervals are wide; differences below are not established unless the interval excludes zero.**

## Discrimination (out-of-fold)

| Model | C-index (95% CI) | AUC 24 mo (95% CI) | AUC 36 mo (95% CI) |
|---|---|---|---|
| clinical | 0.626 (0.531 to 0.714) | 0.655 (0.537 to 0.788) | 0.655 (0.531 to 0.768) |
| omics | 0.347 (0.269 to 0.431) | 0.321 (0.218 to 0.429) | 0.325 (0.225 to 0.438) |
| clinical+omics | 0.589 (0.492 to 0.685) | 0.609 (0.481 to 0.752) | 0.615 (0.488 to 0.729) |

## Paired C-index differences

| Comparison | Delta C (95% CI) | CI excludes 0 |
|---|---|---|
| clinical+omics - clinical | -0.037 (-0.069 to -0.008) | yes |
| omics - clinical | -0.279 (-0.397 to -0.171) | yes |

## Variable importance (clinical+omics, permutation on held-out folds)

| Variable | Mean C-index drop | SD over folds |
|---|---|---|
| path_n | 0.0478 | 0.0617 |
| path_t | 0.0386 | 0.0513 |
| age | 0.0185 | 0.0218 |
| sex | 0.0152 | 0.0173 |
| grade | 0.0087 | 0.0175 |
| smoking | 0.0049 | 0.0178 |
| histology | 0.0047 | 0.0267 |
| egfr | 0.0035 | 0.0346 |
| sig_rsi_placeholder | -0.0002 | 0.0108 |
| sig_hypoxia | -0.0032 | 0.0160 |
| alk | -0.0072 | 0.0195 |
| sig_proliferation | -0.0082 | 0.0204 |

## Notes

- Signature scores are the mean per-gene z-score over the listed genes (z-scored across patients, NaN expression treated as 0). They are unsupervised (no outcome information) but use all patients' expression.
- Signatures used: ['sig_hypoxia', 'sig_proliferation', 'sig_rsi_placeholder']. Their gene lists are in analysis/signatures.csv: they are PLACEHOLDERS until replaced with the supervisor's lists, and 'rsi_placeholder' is a plain mean of 10 genes, not the published radiosensitivity index formula.