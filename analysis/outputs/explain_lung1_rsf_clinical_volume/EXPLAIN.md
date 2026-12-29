# SHAP and LIME: Random survival forest / clinical+volume / lung1

150 held-out patients explained (out-of-fold, frozen repeat 0). SHAP = PermutationExplainer on the risk score, 50 background patients from the training fold. LIME = tabular regression mode, 1000 perturbations.

## Global importance

| Feature | mean abs SHAP | rank SHAP | mean abs LIME | rank LIME |
|---|---|---|---|---|
| oncotwin_volume_cm3 | 21.9268 | 1 | 17.4269 | 1 |
| age | 19.0922 | 2 | 14.2197 | 2 |
| sex_female | 5.8830 | 3 | 4.7494 | 3 |
| n_stage_2 | 4.3832 | 4 | 3.5272 | 4 |
| n_stage_0 | 4.0651 | 5 | 3.1399 | 5 |
| histology_squamous cell carcinoma | 3.7756 | 6 | 3.0130 | 6 |
| t_stage_1.0 | 3.1549 | 7 | 2.5745 | 7 |
| overall_stage_iiib | 2.7140 | 8 | 2.3071 | 8 |
| t_stage_2.0 | 2.5923 | 9 | 2.1591 | 9 |
| histology_large cell | 2.5570 | 10 | 2.0600 | 10 |
| t_stage_4.0 | 1.9155 | 11 | 1.5244 | 11 |
| n_stage_3 | 1.7551 | 12 | 1.1779 | 12 |
| overall_stage_iiia | 1.4057 | 13 | 1.0379 | 13 |
| t_stage_3.0 | 1.3171 | 14 | 0.7558 | 15 |
| overall_stage_i | 1.2429 | 15 | 0.9567 | 14 |

## SHAP vs LIME agreement

- median per-patient Spearman correlation: 0.88
- mean overlap of the top-3 features: 0.76
- Spearman correlation of global rankings: 0.99

## Cautions

- These are explanations of what the model uses, not causal effects.
- Correlated features (e.g. stage components, volume) share credit; ranks can swap between repeats.
- Foundation-model PCA components are not explained because they have no readable meaning.