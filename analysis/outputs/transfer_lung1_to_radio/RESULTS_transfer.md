# Frozen Lung1 -> Radiogenomics transfer (external validation)

Models fitted on Lung1 only (n=420, 372 deaths), applied unchanged to Radiogenomics (n=116, 41 deaths). Paired bootstrap, 1000 resamples. FM features used: 4096 shared columns.

## Step 1: frozen models on Radiogenomics

| Model | C-index (95% CI) | AUC 24 mo | AUC 36 mo |
|---|---|---|---|
| frozen_lung1 / volume | 0.607 (0.512 to 0.708) | 0.652 (0.517 to 0.775) | 0.628 (0.500 to 0.760) |
| frozen_lung1 / fm | 0.527 (0.441 to 0.614) | 0.550 (0.430 to 0.691) | 0.534 (0.418 to 0.653) |
| frozen_lung1 / handcrafted | 0.566 (0.468 to 0.669) | 0.620 (0.485 to 0.760) | 0.578 (0.442 to 0.710) |

| Comparison | Delta C (95% CI) | CI excludes 0 |
|---|---|---|
| frozen_lung1 / fm - frozen_lung1 / volume | -0.080 (-0.213 to +0.044) | no |
| frozen_lung1 / handcrafted - frozen_lung1 / volume | -0.041 (-0.108 to +0.020) | no |
| frozen_lung1 / fm - frozen_lung1 / handcrafted | -0.039 (-0.166 to +0.080) | no |

## Step 2: frozen FM score added to the Radiogenomics clinical model (frozen CV)

| Model | C-index (95% CI) | AUC 24 mo | AUC 36 mo |
|---|---|---|---|
| clinical | 0.653 (0.562 to 0.748) | 0.718 (0.585 to 0.833) | 0.669 (0.538 to 0.792) |
| clinical+frozen_fm | 0.646 (0.557 to 0.743) | 0.710 (0.582 to 0.830) | 0.659 (0.529 to 0.781) |

| Comparison | Delta C (95% CI) | CI excludes 0 |
|---|---|---|
| clinical+frozen_fm - clinical | -0.007 (-0.016 to +0.001) | no |

## Caution

- Different survival endpoints (from treatment vs from surgery) and different scanners: lower transfer performance is expected.
- The 4096 FM columns must come from the same encoder for both cohorts; this script only checks that the column names match.