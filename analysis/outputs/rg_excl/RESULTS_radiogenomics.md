# Multimodal ablation: TCIA NSCLC Radiogenomics (R01 cohort)

115 patients with every data block used, 30 deaths. Overall survival from surgery. Repeated 5-fold CV x 10; 1000 bootstrap resamples; 95% percentile intervals. All models are evaluated on the same patients.
Survival-time source: primary; patients with inconsistent time records excluded: yes (15).

**Small sample: intervals are wide; differences below are not established unless the interval excludes zero.**

## Discrimination (out-of-fold)

| Model | C-index (95% CI) | AUC 24 mo (95% CI) | AUC 36 mo (95% CI) |
|---|---|---|---|
| clinical | 0.636 (0.529 to 0.738) | 0.673 (0.541 to 0.802) | 0.691 (0.563 to 0.813) |
| omics | 0.441 (0.337 to 0.550) | 0.409 (0.279 to 0.557) | 0.421 (0.305 to 0.553) |
| clinical+omics | 0.582 (0.482 to 0.689) | 0.599 (0.463 to 0.739) | 0.626 (0.503 to 0.747) |

## Paired C-index differences

| Comparison | Delta C (95% CI) | CI excludes 0 |
|---|---|---|
| clinical+omics - clinical | -0.054 (-0.100 to -0.011) | yes |
| omics - clinical | -0.195 (-0.324 to -0.069) | yes |

## Variable importance (clinical+omics, permutation on held-out folds)

| Variable | Mean C-index drop | SD over folds |
|---|---|---|
| path_t | 0.0435 | 0.0504 |
| path_n | 0.0289 | 0.0289 |
| sex | 0.0267 | 0.0199 |
| grade | 0.0232 | 0.0389 |
| egfr | 0.0130 | 0.0394 |
| age | 0.0029 | 0.0212 |
| sig_hypoxia | 0.0005 | 0.0161 |
| sig_proliferation | -0.0015 | 0.0170 |
| alk | -0.0101 | 0.0156 |
| smoking | -0.0139 | 0.0254 |
| sig_rsi_placeholder | -0.0159 | 0.0312 |
| histology | -0.0161 | 0.0146 |

## Notes

- Signature scores are the mean per-gene z-score over the listed genes (z-scored across patients, NaN expression treated as 0). They are unsupervised (no outcome information) but use all patients' expression.
- Signatures used: ['sig_hypoxia', 'sig_proliferation', 'sig_rsi_placeholder']. Their gene lists are in analysis/signatures.csv: they are PLACEHOLDERS until replaced with the supervisor's lists, and 'rsi_placeholder' is a plain mean of 10 genes, not the published radiosensitivity index formula.