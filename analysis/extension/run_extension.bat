@echo off
REM Run from the repository root:  analysis\extension\run_extension.bat
REM Step 0 (once):  pip install scikit-survival shap lime anthropic
REM LLM steps need:  set ANTHROPIC_API_KEY=your-key   (steps 4-5 are skipped if it is not set)

echo === 1. Cox baseline + frozen splits (skip if analysis\outputs\fm_lung1 already exists) ===
if not exist analysis\outputs\fm_lung1\splits.csv python analysis\fm_ablation.py --cohort lung1
if not exist analysis\outputs\fm_radio\splits.csv python analysis\fm_ablation.py --cohort radio

echo === 2. Tree / forest / boosting models ===
python analysis\extension\tree_models.py --cohort lung1
python analysis\extension\tree_models.py --cohort radio

echo === 3. SHAP + LIME ===
python analysis\extension\explain_shap_lime.py --cohort lung1 --model cox --block clinical+volume
python analysis\extension\explain_shap_lime.py --cohort lung1 --model rsf --block clinical+volume
python analysis\extension\explain_shap_lime.py --cohort radio --model rsf --block clinical

echo === 4. Late fusion and frozen Lung1 to Radiogenomics transfer ===
python analysis\extension\late_fusion.py --cohort lung1
python analysis\extension\late_fusion.py --cohort radio
python analysis\extension\transfer.py

if "%ANTHROPIC_API_KEY%"=="" (
  echo ANTHROPIC_API_KEY not set: skipping the LLM comparisons.
  goto :eof
)
echo === 5. LLM vs mechanistic twin ===
python analysis\extension\llm_survival.py --cohort lung1
python analysis\extension\llm_survival.py --cohort radio
python analysis\extension\llm_forecast.py
