#!/usr/bin/env python
"""LLM vs mechanistic twin vs statistical models, for survival risk on REAL patients.

Question: given the same patient information, is a language model's prognosis better than the mechanistic
twin's risk score, and how does it compare with the trained Cox / forest models? Same metrics as the rest of
the paper: C-index, time-dependent AUC, paired patient-level bootstrap, 24-month calibration.

Conditions (what the LLM is shown; the identifier and all dates are NEVER sent):
  twin_inputs      age, overall stage, histology            (exactly what the twin sees; Lung1 only)
  clinical         all clinical fields of the cohort
  clinical+volume  clinical fields + the automatically measured tumour volume

The LLM and the twin are zero-shot (nothing is trained), so they need no cross-validation: every patient gets
one prediction. They are compared with the saved out-of-fold Cox predictions on exactly the same patients.

Honest limits to report: (1) the LLM may have seen public TCIA data in pre-training (contamination can not be
ruled out); (2) answers are coarse, so risk has many ties; (3) results can change with model version and prompt.

Usage (repo root):
  set ANTHROPIC_API_KEY=...                       (Windows cmd)
  python analysis/extension/llm_survival.py --cohort lung1 --limit 30        # pilot, a few cents
  python analysis/extension/llm_survival.py --cohort lung1                   # full run (about 1,300 short calls)
  python analysis/extension/llm_survival.py --cohort radio
  python analysis/extension/llm_survival.py --cohort lung1 --mock            # free pipeline test, no API
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
from llm_client import LLMClient, extract_json
from oncotwin.survival_eval import bootstrap_metrics, calibration_table

DEFAULT_MODEL = "claude-sonnet-5-5"
HORIZONS_M = (12, 24, 36)
CONTEXT = {"lung1": "the start of treatment (patients with non-small cell lung cancer treated with radiotherapy, with or without chemotherapy)",
           "radio": "surgery (patients with non-small cell lung cancer who had a resection)"}
SYSTEM = ("You are an expert thoracic oncologist helping with a retrospective research study. For the patient described, "
          "estimate the probability of being ALIVE at 12, 24 and 36 months after {ctx}. Use only the information given. "
          "Reply with ONLY a JSON object: {{\"p_alive_12m\": x, \"p_alive_24m\": y, \"p_alive_36m\": z}} with probabilities "
          "between 0 and 1 that do not increase over time. No other text.")


def _fmt(v):
    return "unknown" if pd.isna(v) else (f"{v:.0f}" if isinstance(v, (int, float, np.floating)) and float(v).is_integer() else str(v))


def describe(row, cohort, cond):
    """Text description of one patient. Never includes PatientID, dates or survival."""
    f = [f"age: {_fmt(row.get('age'))} years"]
    if cohort == "lung1":
        f.append(f"overall stage: {_fmt(row.get('overall_stage'))}")
        f.append(f"histology: {_fmt(row.get('histology'))}")
        if cond != "twin_inputs":
            f += [f"sex: {_fmt(row.get('sex'))}", f"clinical T stage: {_fmt(row.get('t_stage'))}",
                  f"clinical N stage: {_fmt(row.get('n_stage'))}", f"clinical M stage: {_fmt(row.get('m_stage'))}"]
    else:
        f += [f"sex: {_fmt(row.get('sex'))}", f"smoking status: {_fmt(row.get('smoking'))}", f"histology: {_fmt(row.get('histology'))}",
              f"pathological T stage: {_fmt(row.get('path_t'))}", f"pathological N stage: {_fmt(row.get('path_n'))}",
              f"tumour grade: {_fmt(row.get('grade'))}"]
    if cond == "clinical+volume":
        f.append(f"tumour volume on baseline CT (automatic segmentation): {float(row['oncotwin_volume_cm3']):.1f} cm3")
    return "Patient:\n- " + "\n- ".join(f)


def parse_probs(text):
    d = extract_json(text)
    if not isinstance(d, dict):
        return None
    try:
        p = np.array([float(d[f"p_alive_{h}m"]) for h in HORIZONS_M])
    except (KeyError, TypeError, ValueError):
        return None
    if np.any(~np.isfinite(p)) or np.any(p < 0) or np.any(p > 1):
        return None
    return np.clip(np.minimum.accumulate(p), 0.001, 0.999)   # survival cannot increase


def twin_risk(df, real_volume):
    from oncotwin import OncoTwinEngine
    from oncotwin.domain import PatientFeatures
    stage = {"i": 1, "ii": 2, "iii": 3, "iiia": 3, "iiib": 3, "iv": 4}
    eng, out = OncoTwinEngine(), []
    for _, r in df.iterrows():
        s = stage.get(str(r.get("overall_stage")).strip().lower())
        if s is None or pd.isna(r.get("age")):
            out.append(np.nan); continue
        pf = PatientFeatures(age=int(r["age"]), stage=s, histology=str(r.get("histology") or "nsclc"),
                             baseline_volume_cm3=float(r["oncotwin_volume_cm3"]) if real_volume else 40.0)
        out.append(eng.explain(eng.create_twin("x", pf))["growth_rate_per_day"])
    out = np.array(out, float)
    return np.where(np.isnan(out), np.nanmedian(out), out)


def mock_fn(system, user):
    """Free stand-in for the API, only for testing the pipeline: a noisy rule of thumb."""
    age = float(re.search(r"age: (\d+)", user).group(1))
    st = re.search(r"overall stage: (\w+)", user)
    s = {"I": 0, "II": 1, "IIIA": 2, "IIIB": 3, "IV": 4}.get(st.group(1).upper() if st else "II", 1)
    h = hash(user) % 100 / 400
    base = np.clip(0.8 - 0.12 * s - 0.004 * (age - 65) - h, 0.05, 0.95)
    return json.dumps({"p_alive_12m": round(base, 2), "p_alive_24m": round(base * 0.75, 2), "p_alive_36m": round(base * 0.6, 2)})


def main(argv=None):
    ap = C.add_cohort_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    ap.add_argument("--model", default=None, help="model id (default for anthropic: claude-sonnet-5-5; required for openai)")
    ap.add_argument("--conditions", nargs="+", default=None)
    ap.add_argument("--samples", type=int, default=1, help=">1: ask several times at temperature 0.7 and average")
    ap.add_argument("--limit", type=int, default=None, help="only the first N patients (pilot run)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mock", action="store_true", help="no API: use a fake rule-based answerer to test the pipeline")
    ap.add_argument("--models-dir", default=None, help="folder written by tree_models.py (default analysis/outputs/models_<cohort>)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    if a.model is None:
        if a.provider == "openai" and not a.mock:
            raise SystemExit("Give the exact OpenAI model id with --model <id>.")
        a.model = DEFAULT_MODEL
    out = Path(a.out or C.ROOT / f"analysis/outputs/llm_survival_{a.cohort}")
    out.mkdir(parents=True, exist_ok=True)
    df, time, event, blocks, _ = C.load_everything_no_splits(a) if hasattr(C, "load_everything_no_splits") else C.load_everything(a)
    conds = a.conditions or (["twin_inputs", "clinical", "clinical+volume"] if a.cohort == "lung1" else ["clinical", "clinical+volume"])
    if a.cohort == "radio" and "twin_inputs" in conds:
        raise SystemExit("The twin needs overall stage, which the Radiogenomics file does not have: twin comparison is Lung1 only.")
    idx = np.arange(len(df) if not a.limit else min(a.limit, len(df)))
    temp = 0.0 if a.samples == 1 else 0.7
    client = LLMClient(a.model, out / "llm_cache.jsonl", temperature=temp, workers=a.workers, mock_fn=mock_fn if a.mock else None, provider=a.provider)

    horizons_m = a.horizons_months or C.fa.DEFAULTS[a.cohort]["horizons"]
    horizons = [m * C.DAYS_PER_MONTH for m in horizons_m]
    calib_h = a.calib_month * C.DAYS_PER_MONTH
    system = SYSTEM.format(ctx=CONTEXT[a.cohort])

    risk, p24, fails, shown = {}, {}, {}, {}
    for cond in conds:
        texts = [describe(df.iloc[i], a.cohort, cond) for i in idx]
        shown[cond] = texts[0]
        jobs = [(system, t, k) for t in texts for k in range(a.samples)]
        print(f"[{cond}] {len(jobs)} requests (cached ones are free)", flush=True)
        replies = client.complete_many(jobs)
        P = np.full((len(idx), 3), np.nan)
        for j in range(len(idx)):
            ps = [parse_probs(replies[j * a.samples + k]) for k in range(a.samples)]
            ps = [p for p in ps if p is not None]
            if ps:
                P[j] = np.mean(ps, axis=0)
        bad = np.isnan(P[:, 0])
        fails[cond] = int(bad.sum())
        if bad.all():
            raise SystemExit(f"No parsable answers for {cond}. Check llm_cache.jsonl.")
        P[bad] = np.nanmedian(P, axis=0)        # an unparsable answer gets the cohort median (counted in the report)
        risk[f"llm|{cond}"] = (1 - P).mean(axis=1)
        p24[f"llm|{cond}"] = P[:, 1]
        print(f"    unparsable answers: {fails[cond]}", flush=True)
    (out / "example_prompt.txt").write_text("SYSTEM:\n" + system + "\n\n" + "\n\n".join(f"[{c}]\n{t}" for c, t in shown.items()), encoding="utf-8")

    sub = df.iloc[idx].reset_index(drop=True)
    t_, e_ = time[idx], event[idx]
    if a.cohort == "lung1":
        risk["twin|default_volume"] = twin_risk(sub, False)
        risk["twin|real_volume"] = twin_risk(sub, True)
    # saved statistical models on the same patients (out-of-fold)
    cox = pd.read_csv(C.fm_dir(a) / "oof_predictions.csv").set_index("PatientID").reindex(sub["PatientID"])
    for b in ("clinical", "volume", "clinical+volume", "fm"):
        if f"risk_{b}" in cox and not cox[f"risk_{b}"].isna().any():
            risk[f"cox|{b}"] = cox[f"risk_{b}"].to_numpy(float)
    md = Path(a.models_dir) if a.models_dir else C.ROOT / f"analysis/outputs/models_{a.cohort}"
    if (md / "oof_predictions.csv").exists():
        tr = pd.read_csv(md / "oof_predictions.csv").set_index("PatientID").reindex(sub["PatientID"])
        for c in ("rsf|clinical+volume", "rsf|clinical"):
            if f"risk_{c}" in tr and not tr[f"risk_{c}"].isna().any():
                risk[c] = tr[f"risk_{c}"].to_numpy(float)

    pairs = []
    for c in conds:
        for ref in ("twin|default_volume", "twin|real_volume", f"cox|{c}", "cox|clinical", "cox|volume"):
            if ref in risk and ref != f"llm|{c}":
                pairs.append((f"llm|{c}", ref))
    if "twin|default_volume" in risk:
        pairs += [("cox|clinical", "twin|default_volume"), ("twin|real_volume", "twin|default_volume")]
    pairs = list(dict.fromkeys(pairs))
    boot = bootstrap_metrics(t_, e_, risk, horizons, a.bootstrap, a.seed, pairs)
    calib = {m: calibration_table(t_, e_, p, calib_h, seed=a.seed) for m, p in p24.items()}
    for m in ("cox|clinical", "cox|clinical+volume"):
        col = f"surv{int(a.calib_month)}m_{m.split('|')[1]}"
        if col in cox and not cox[col].isna().any():
            calib[m] = calibration_table(t_, e_, cox[col].to_numpy(float), calib_h, seed=a.seed)

    pd.DataFrame({"PatientID": sub["PatientID"], "time_days": t_, "event": e_.astype(int),
                  **{f"risk_{m}": v for m, v in risk.items()}}).to_csv(out / "predictions.csv", index=False)
    ties = {m: float(1 - len(np.unique(np.round(v, 6))) / len(v)) for m, v in risk.items()}
    (out / "results.json").write_text(json.dumps({"config": {**vars(a), "n": int(len(idx)), "events": int(e_.sum())},
                                                  "unparsable": fails, "bootstrap": boot, "calibration": calib,
                                                  "tie_fraction": ties}, indent=2, default=float))

    L = [f"# LLM vs mechanistic twin vs statistical models: {a.cohort}", "",
         f"{len(idx)} patients, {int(e_.sum())} deaths. LLM: `{a.model}`, zero-shot, {a.samples} sample(s) per patient, no identifiers or dates sent. "
         f"Paired bootstrap with {boot['n_boot']} resamples. Cox / forest numbers are out-of-fold on the frozen splits.", "",
         "## Discrimination", "", "| Model | C-index (95% CI) | " + " | ".join(f"AUC {int(h)} mo" for h in horizons_m) + " |",
         "|---|---|" + "---|" * len(horizons_m)]
    for m, r in boot["models"].items():
        L.append(C.table_row(m.replace("|", " / "), r, horizons_m))
    L += ["", "## Paired C-index differences (positive = first model better)", "", "| Comparison | Delta C (95% CI) | CI excludes 0 |", "|---|---|---|"]
    for k, v in boot["pairs"].items():
        L.append(f"| {k.replace('|', ' / ')} | {v['delta']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f}) | {'yes' if v['excludes_zero'] else 'no'} |")
    L += ["", f"## Calibration at {int(a.calib_month)} months (mean absolute error; the twin gives no survival probability)", "", "| Model | Error |", "|---|---|"]
    L += [f"| {m.replace('|', ' / ')} | {c['mean_abs_calibration_error']:.3f} |" for m, c in calib.items()]
    L += ["", "## Quality checks", "", "| Model | Unparsable answers | Share of tied risk values |", "|---|---|---|"]
    for m in risk:
        L.append(f"| {m.replace('|', ' / ')} | {fails.get(m.split('|', 1)[1], '-') if m.startswith('llm') else '-'} | {ties[m]:.0%} |")
    L += ["", "## Cautions", "",
          "- The LLM may have seen the public TCIA data during training; this cannot be excluded.",
          "- The twin here is fed only age, stage and histology (and a default or measured volume); it is not given any scan-derived growth information.",
          "- Different prompts or model versions can change the numbers; the cache file lets anyone re-score the same answers."]
    (out / "RESULTS_llm_survival.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L)); print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
