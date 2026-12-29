# SHAP and LIME: Ridge Cox / clinical+volume / lung1

150 held-out patients explained (out-of-fold, frozen repeat 0). SHAP = PermutationExplainer on the risk score, 50 background patients from the training fold. LIME = tabular regression mode, 1000 perturbations.

## Global importance

| Feature | mean abs SHAP | rank SHAP | mean abs LIME | rank LIME |
|---|---|---|---|---|
| overall_stage_iiib | 0.3910 | 1 | 0.3808 | 1 |
| t_stage_2.0 | 0.2697 | 2 | 0.2689 | 2 |
| t_stage_1.0 | 0.2333 | 3 | 0.2164 | 4 |
| overall_stage_iiia | 0.2317 | 4 | 0.2253 | 3 |
| t_stage_4.0 | 0.1522 | 5 | 0.1503 | 5 |
| oncotwin_volume_cm3 | 0.1454 | 6 | 0.1402 | 6 |
| t_stage_3.0 | 0.1369 | 7 | 0.1353 | 7 |
| overall_stage_i | 0.1194 | 8 | 0.1187 | 8 |
| n_stage_0 | 0.1051 | 9 | 0.1053 | 9 |
| n_stage_3 | 0.1041 | 10 | 0.1020 | 10 |
| age | 0.0959 | 11 | 0.0946 | 11 |
| overall_stage_ii | 0.0756 | 12 | 0.0743 | 12 |
| histology_large cell | 0.0722 | 13 | 0.0718 | 13 |
| sex_female | 0.0641 | 14 | 0.0648 | 14 |
| histology_squamous cell carcinoma | 0.0459 | 15 | 0.0463 | 15 |

## SHAP vs LIME agreement

- median per-patient Spearman correlation: 0.99
- mean overlap of the top-3 features: 0.92
- Spearman correlation of global rankings: 1.00

## Cautions

- These are explanations of what the model uses, not causal effects.
- Correlated features (e.g. stage components, volume) share credit; ranks can swap between repeats.
- Foundation-model PCA components are not explained because they have no readable meaning.