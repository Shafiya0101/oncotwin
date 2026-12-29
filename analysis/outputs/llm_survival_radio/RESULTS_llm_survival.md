# LLM vs mechanistic twin vs statistical models: radio

116 patients, 41 deaths. LLM: `gpt-6.3-astra`, zero-shot, 1 sample(s) per patient, no identifiers or dates sent. Paired bootstrap with 1000 resamples. Cox / forest numbers are out-of-fold on the frozen splits.

## Discrimination

| Model | C-index (95% CI) | AUC 24 mo | AUC 36 mo |
|---|---|---|---|
| llm / clinical | 0.677 (0.593 to 0.756) | 0.715 (0.585 to 0.826) | 0.717 (0.593 to 0.817) |
| llm / clinical+volume | 0.674 (0.588 to 0.757) | 0.712 (0.578 to 0.830) | 0.709 (0.591 to 0.820) |
| cox / clinical | 0.653 (0.562 to 0.748) | 0.718 (0.585 to 0.833) | 0.669 (0.538 to 0.792) |
| cox / volume | 0.550 (0.446 to 0.657) | 0.556 (0.399 to 0.705) | 0.564 (0.427 to 0.704) |
| cox / clinical+volume | 0.652 (0.561 to 0.747) | 0.712 (0.584 to 0.829) | 0.664 (0.534 to 0.786) |
| cox / fm | 0.636 (0.551 to 0.719) | 0.708 (0.598 to 0.808) | 0.640 (0.511 to 0.763) |
| rsf / clinical+volume | 0.611 (0.521 to 0.697) | 0.669 (0.544 to 0.788) | 0.633 (0.512 to 0.751) |
| rsf / clinical | 0.593 (0.503 to 0.674) | 0.655 (0.530 to 0.768) | 0.607 (0.489 to 0.720) |

## Paired C-index differences (positive = first model better)

| Comparison | Delta C (95% CI) | CI excludes 0 |
|---|---|---|
| llm / clinical - cox / clinical | +0.024 (-0.026 to +0.076) | no |
| llm / clinical - cox / volume | +0.128 (+0.028 to +0.225) | yes |
| llm / clinical+volume - cox / clinical+volume | +0.022 (-0.025 to +0.073) | no |
| llm / clinical+volume - cox / clinical | +0.021 (-0.026 to +0.072) | no |
| llm / clinical+volume - cox / volume | +0.124 (+0.033 to +0.212) | yes |

## Calibration at 24 months (mean absolute error; the twin gives no survival probability)

| Model | Error |
|---|---|
| llm / clinical | 0.040 |
| llm / clinical+volume | 0.046 |
| cox / clinical | 0.067 |
| cox / clinical+volume | 0.060 |

## Quality checks

| Model | Unparsable answers | Share of tied risk values |
|---|---|---|
| llm / clinical | 0 | 45% |
| llm / clinical+volume | 0 | 41% |
| cox / clinical | - | 0% |
| cox / volume | - | 0% |
| cox / clinical+volume | - | 0% |
| cox / fm | - | 0% |
| rsf / clinical+volume | - | 0% |
| rsf / clinical | - | 0% |

## Cautions

- The LLM may have seen the public TCIA data during training; this cannot be excluded.
- The twin here is fed only age, stage and histology (and a default or measured volume); it is not given any scan-derived growth information.
- Different prompts or model versions can change the numbers; the cache file lets anyone re-score the same answers.