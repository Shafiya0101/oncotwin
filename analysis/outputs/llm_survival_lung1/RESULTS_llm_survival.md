# LLM vs mechanistic twin vs statistical models: lung1

420 patients, 372 deaths. LLM: `gpt-6.3-astra`, zero-shot, 1 sample(s) per patient, no identifiers or dates sent. Paired bootstrap with 1000 resamples. Cox / forest numbers are out-of-fold on the frozen splits.

## Discrimination

| Model | C-index (95% CI) | AUC 12 mo | AUC 24 mo | AUC 36 mo |
|---|---|---|---|---|
| llm / twin_inputs | 0.521 (0.487 to 0.553) | 0.550 (0.488 to 0.607) | 0.511 (0.450 to 0.568) | 0.533 (0.473 to 0.588) |
| llm / clinical+volume | 0.579 (0.547 to 0.610) | 0.624 (0.564 to 0.678) | 0.610 (0.555 to 0.660) | 0.639 (0.585 to 0.690) |
| twin / default_volume | 0.515 (0.479 to 0.547) | 0.547 (0.488 to 0.605) | 0.504 (0.447 to 0.557) | 0.502 (0.435 to 0.559) |
| twin / real_volume | 0.515 (0.479 to 0.547) | 0.547 (0.488 to 0.605) | 0.504 (0.447 to 0.557) | 0.502 (0.435 to 0.559) |
| cox / clinical | 0.542 (0.509 to 0.572) | 0.540 (0.474 to 0.599) | 0.566 (0.508 to 0.620) | 0.571 (0.512 to 0.629) |
| cox / volume | 0.586 (0.553 to 0.618) | 0.631 (0.573 to 0.685) | 0.638 (0.582 to 0.690) | 0.645 (0.586 to 0.700) |
| cox / clinical+volume | 0.570 (0.535 to 0.602) | 0.590 (0.526 to 0.647) | 0.605 (0.551 to 0.657) | 0.609 (0.553 to 0.663) |
| cox / fm | 0.571 (0.540 to 0.605) | 0.652 (0.597 to 0.706) | 0.600 (0.548 to 0.657) | 0.585 (0.528 to 0.649) |
| rsf / clinical+volume | 0.584 (0.553 to 0.615) | 0.617 (0.556 to 0.672) | 0.624 (0.568 to 0.675) | 0.633 (0.578 to 0.690) |
| rsf / clinical | 0.551 (0.520 to 0.581) | 0.564 (0.503 to 0.619) | 0.562 (0.503 to 0.615) | 0.571 (0.512 to 0.629) |

## Paired C-index differences (positive = first model better)

| Comparison | Delta C (95% CI) | CI excludes 0 |
|---|---|---|
| llm / twin_inputs - twin / default_volume | +0.006 (-0.022 to +0.033) | no |
| llm / twin_inputs - twin / real_volume | +0.006 (-0.022 to +0.033) | no |
| llm / twin_inputs - cox / clinical | -0.021 (-0.066 to +0.023) | no |
| llm / twin_inputs - cox / volume | -0.065 (-0.108 to -0.021) | yes |
| llm / clinical+volume - twin / default_volume | +0.064 (+0.029 to +0.099) | yes |
| llm / clinical+volume - twin / real_volume | +0.064 (+0.029 to +0.099) | yes |
| llm / clinical+volume - cox / clinical+volume | +0.010 (-0.021 to +0.037) | no |
| llm / clinical+volume - cox / clinical | +0.038 (+0.001 to +0.070) | yes |
| llm / clinical+volume - cox / volume | -0.006 (-0.032 to +0.021) | no |
| cox / clinical - twin / default_volume | +0.027 (-0.022 to +0.079) | no |
| twin / real_volume - twin / default_volume | +0.000 (+0.000 to +0.000) | no |

## Calibration at 24 months (mean absolute error; the twin gives no survival probability)

| Model | Error |
|---|---|
| llm / twin_inputs | 0.104 |
| llm / clinical+volume | 0.075 |
| cox / clinical | 0.075 |
| cox / clinical+volume | 0.039 |

## Quality checks

| Model | Unparsable answers | Share of tied risk values |
|---|---|---|
| llm / twin_inputs | 0 | 70% |
| llm / clinical+volume | 0 | 67% |
| twin / default_volume | - | 94% |
| twin / real_volume | - | 94% |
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