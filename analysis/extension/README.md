# Extension experiments

Everything here reuses the frozen splits, the paired bootstrap and the saved out-of-fold predictions of the main
pipeline, so new numbers are directly comparable with the paper's tables. Nothing in `src/` or the existing
`analysis/*.py` files is modified.

## Install (once)
    pip install scikit-survival shap lime anthropic

## Run order (repo root; the raw data in data/real/ must be present)
1. `python analysis/fm_ablation.py --cohort lung1` (and `radio`): writes the frozen splits and Cox predictions (skip if done).
2. `analysis/extension/tree_models.py --cohort lung1|radio`: decision tree, random survival forest, extra trees, gradient boosting vs ridge Cox, blocks volume / clinical / FM / clinical+volume / clinical+FM.
3. `analysis/extension/explain_shap_lime.py --cohort lung1 --model rsf --block clinical+volume`: out-of-fold SHAP and LIME, agreement statistics, plots. Run once with `--model cox` as a sanity check (SHAP and LIME must agree, about 0.98).
4. `analysis/extension/late_fusion.py --cohort lung1|radio`: averaged and stacked block scores vs early fusion.
5. `analysis/extension/transfer.py`: Lung1-fitted models frozen and applied to Radiogenomics (external validation), then the frozen FM score added to the Radiogenomics clinical model.
6. LLM vs mechanistic twin (needs an API key, see below):
   - `llm_survival.py --cohort lung1|radio`: real-patient survival risk, same metrics; twin comparison is Lung1 only (Radiogenomics has no overall stage).
   - `llm_forecast.py`: tumour-volume forecasts on the synthetic cohort (MAE, 90% coverage, paired bootstrap).

`run_extension.bat` runs all of it. Outputs go to `analysis/outputs/<name>/` as `RESULTS_*.md`, `results.json`, CSVs and figures.

## API key (Anthropic or OpenAI)
OpenAI instead: `set OPENAI_API_KEY=...` and add `--provider openai --model <exact model id>` to llm_survival.py / llm_forecast.py. `pip install openai` first.

### Anthropic
A Claude chat subscription is not an API key. Ask for a key from the Anthropic Console (console.anthropic.com), for example through your school's organisation.
    set ANTHROPIC_API_KEY=your-key-here        (Windows cmd, this window only)
Never put the key in a file or commit it. Always pilot first: `--limit 20`. Answers are cached in `llm_cache.jsonl`, so interrupted runs resume for free
and re-running costs nothing. A full Lung1 survival run is about 1,300 short requests, Radiogenomics about 230, forecasting 80; check current pricing in the Console before a full run.
`--model` selects the model (default `claude-sonnet-5-5`). `--mock` tests the pipeline without any API.
Patient IDs and dates are never sent; the exact prompts are saved in `example_prompt.txt`.

## More permutations / seeds (existing script, no new code)
    python analysis/fm_ablation.py --cohort lung1 --permutations 1000 --perm-repeats 1 --out analysis/outputs/fm_lung1_perm
    python analysis/fm_ablation.py --cohort lung1 --seed 100 --out analysis/outputs/fm_lung1_seed100
(a new `--seed` makes new splits; keep the originals for the paper tables).

## Honest limits
- Synthetic forecasting favours the twin: the data come from its own growth law.
- The LLM may have seen public TCIA data in training; zero-shot answers are coarse (many ties).
- Not possible without raw CT, encoder weights and a GPU: own embedding extraction, crop-size sweep, second encoder.
- Gene signatures cannot be truly pre-specified now that outcomes were seen; at most declare them as post hoc.
- Tests: `pytest tests/test_extension.py` (fake data, mock LLM).
