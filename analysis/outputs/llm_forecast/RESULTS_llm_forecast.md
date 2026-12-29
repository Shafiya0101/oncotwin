# LLM vs mechanistic twin: tumour-volume forecast (synthetic cohort)

80 test patients (seed 2), first 2 scans shown, later scans forecast. Twin estimator trained on 120 patients (seed 1). LLM `gpt-6.3-astra`, zero-shot, 1 sample(s). Unparsable LLM answers (patients dropped from all rows): 0.

| Method | MAE (cm3) | 90% coverage | Mean interval width (cm3) | Points |
|---|---|---|---|---|
| twin: heuristic | 15.9 | 31% | 11.3 | 160 |
| twin: learned | 14.4 | 36% | 14.4 | 160 |
| twin: learned + noise | 13.3 | 96% | 91.0 | 160 |
| LLM: gpt-6.3-astra | 260.4 | 51% | 676.9 | 160 |

## MAE difference to the LLM (method minus LLM; negative = method better), patient-clustered bootstrap

| Method | Difference (95% CI) | CI excludes 0 |
|---|---|---|
| twin: heuristic | -244.5 (-273.7 to -215.1) | yes |
| twin: learned | -246.0 (-276.6 to -215.7) | yes |
| twin: learned + noise | -247.1 (-277.7 to -216.9) | yes |

## Caution

- The data are simulated from the twin's own growth law, so the twin has a built-in advantage. This is a pipeline check and a
  best case for the mechanistic model, not evidence about real tumours.