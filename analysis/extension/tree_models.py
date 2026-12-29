#!/usr/bin/env python
"""Tree and ensemble survival models vs the ridge Cox model, on the same patients, frozen splits and bootstrap.

Why: the Cox model is linear. This checks whether non-linear models (a single decision tree, random survival
forest, extra survival trees, gradient-boosted survival trees) find signal that a linear model misses, for the
same feature blocks (volume, clinical, FM, clinical+volume, clinical+FM, ...).

Prerequisite: analysis/fm_ablation.py --cohort <c> has been run (it writes the frozen splits and the Cox
out-of-fold predictions that this script compares against).

Usage (repo root):
  python analysis/extension/tree_models.py --cohort lung1
  python analysis/extension/tree_models.py --cohort radio --models rsf gbsa tree
  python analysis/extension/tree_models.py --cohort lung1 --repeats 2 --bootstrap 200      # quick smoke test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
from models import HYPERPARAMETERS, LABELS, SkSurvModel
from oncotwin.survival_eval import BlockPreprocessor, bootstrap_metrics, calibration_table

DEFAULT_BLOCKS = ["volume", "clinical", "fm", "clinical+volume", "clinical+fm"]


def cv_model(kind, X, spec, time, event, splits, calib_h, seed, n_jobs):
    n = len(time)
    oof = np.zeros((len(splits), n))
    surv = np.zeros((len(splits), n))
    chosen = []
    for r in range(len(splits)):
        for f in np.unique(splits[r]):
            te, tr = np.where(splits[r] == f)[0], np.where(splits[r] != f)[0]
            prep = BlockPreprocessor(spec).fit(X[tr])
            xtr, xte = prep.transform(X[tr]), prep.transform(X[te])
            m = SkSurvModel(kind, seed=seed + r, n_jobs=n_jobs).fit(xtr, time[tr], event[tr])
            oof[r, te] = C.standardise_oof(m.predict(xtr), m.predict(xte))
            surv[r, te] = m.predict_survival(xte, calib_h)
            if kind == "tree":
                chosen.append(m.chosen_)
    return oof.mean(axis=0), surv.mean(axis=0), chosen


def main(argv=None):
    ap = C.add_cohort_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--models", nargs="+", default=["tree", "rsf", "est", "gbsa"], choices=list(HYPERPARAMETERS))
    ap.add_argument("--blocks", nargs="+", default=DEFAULT_BLOCKS)
    ap.add_argument("--repeats", type=int, default=None, help="use only the first N frozen repeats (default: all)")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    out = Path(a.out or C.ROOT / f"analysis/outputs/models_{a.cohort}")
    out.mkdir(parents=True, exist_ok=True)
    df, time, event, blocks, splits = C.load_everything(a)
    if a.repeats:
        splits = splits[: a.repeats]
    n, ev = len(df), int(event.sum())
    horizons_m = a.horizons_months or C.fa.DEFAULTS[a.cohort]["horizons"]
    horizons = [m * C.DAYS_PER_MONTH for m in horizons_m]
    calib_h = a.calib_month * C.DAYS_PER_MONTH
    specs = C.fa.model_specs(a.cohort)
    block_specs = {b: specs[b] for b in a.blocks if b in specs}
    print(f"{a.cohort}: {n} patients, {ev} deaths; {len(splits)} frozen CV repeats; models {a.models}; blocks {list(block_specs)}")

    # ridge Cox out-of-fold predictions saved by fm_ablation.py (same patients, same splits)
    cox_path = C.fm_dir(a) / "oof_predictions.csv"
    cox = pd.read_csv(cox_path).set_index("PatientID").reindex(df["PatientID"])
    if cox.isna().any().any():
        raise SystemExit(f"{cox_path} does not match the cohort; re-run fm_ablation.py.")
    cal_col = f"surv{int(a.calib_month)}m_"

    risk, surv_pred, tuned = {}, {}, {}
    for b in block_specs:
        risk[f"cox|{b}"] = cox[f"risk_{b}"].to_numpy(float)
        surv_pred[f"cox|{b}"] = cox[f"{cal_col}{b}"].to_numpy(float) if f"{cal_col}{b}" in cox else None
    for kind in a.models:
        for b, parts in block_specs.items():
            X, spec, _ = C.design(blocks, parts, a.pca)
            print(f"  {LABELS[kind]:26s} {b}", flush=True)
            r, s, ch = cv_model(kind, X, spec, time, event, splits, calib_h, a.seed, a.n_jobs)
            risk[f"{kind}|{b}"], surv_pred[f"{kind}|{b}"] = r, s
            if ch:
                tuned[f"{kind}|{b}"] = ch
    pairs = [(f"{k}|{b}", f"cox|{b}") for k in a.models for b in block_specs]
    # the question the paper asks: does any model beat tumour volume?
    if "volume" in block_specs:
        pairs += [(f"{k}|{b}", "cox|volume") for k in a.models for b in block_specs if b not in ("volume",) and "fm" in b and "+" not in b]
    boot = bootstrap_metrics(time, event, risk, horizons, a.bootstrap, a.seed, pairs)
    calib = {m: calibration_table(time, event, s, calib_h, seed=a.seed) for m, s in surv_pred.items()
             if s is not None and m.split("|")[1] in ("clinical+volume", "clinical+fm", "fm", "volume")}

    oof = pd.DataFrame({"PatientID": df["PatientID"], "time_days": time, "event": event.astype(int)})
    for m, v in risk.items():
        oof[f"risk_{m}"] = v
    for m, v in surv_pred.items():
        if v is not None:
            oof[f"surv{int(a.calib_month)}m_{m}"] = v
    oof.to_csv(out / "oof_predictions.csv", index=False)
    res = {"config": {**vars(a), "n_patients": n, "n_events": ev, "repeats_used": len(splits)},
           "hyperparameters": {k: HYPERPARAMETERS[k] for k in a.models}, "tree_choices": tuned,
           "bootstrap": boot, "calibration": calib, "horizons_months": horizons_m}
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))

    L = [f"# Tree and ensemble survival models: {a.cohort}", "",
         f"{n} patients, {ev} deaths. Same patients, frozen splits ({len(splits)} repeats of 5-fold CV) and paired bootstrap "
         f"({boot['n_boot']} resamples) as the ridge Cox results. Preprocessing (imputation, scaling, correlation filter, PCA) is fitted on training folds only.",
         "", "## Hyper-parameters (fixed in advance)", ""]
    L += [f"- **{LABELS[k]}**: {HYPERPARAMETERS[k]}" for k in a.models]
    L += ["", "## Discrimination (out-of-fold)", "",
          "| Model | C-index (95% CI) | " + " | ".join(f"AUC {int(h)} mo" for h in horizons_m) + " |",
          "|---|---|" + "---|" * len(horizons_m)]
    for m, r in boot["models"].items():
        kind, b = m.split("|")
        L.append(C.table_row(f"{LABELS[kind]} / {b}", r, horizons_m))
    L += ["", "## Paired C-index differences (positive = first model better)", "",
          "| Comparison | Delta C (95% CI) | CI excludes 0 |", "|---|---|---|"]
    for k, v in boot["pairs"].items():
        L.append(f"| {k.replace('|', ' / ')} | {v['delta']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f}) | {'yes' if v['excludes_zero'] else 'no'} |")
    L += ["", f"## Calibration at {int(a.calib_month)} months (mean absolute error, 5 risk groups)", "",
          "| Model | Error |", "|---|---|"]
    for m, c in calib.items():
        kind, b = m.split("|")
        L.append(f"| {LABELS[kind]} / {b} | {c['mean_abs_calibration_error']:.3f} |")
    if tuned:
        L += ["", "## Decision-tree settings chosen in the inner CV", ""]
        for m, ch in tuned.items():
            depths = pd.Series([c["max_depth"] for c in ch]).value_counts().to_dict()
            leaves = pd.Series([c["min_samples_leaf"] for c in ch]).value_counts().to_dict()
            L.append(f"- {m}: depth {depths}; min leaf {leaves}")
    L += ["", "## Notes", "",
          "- A model is only called better when the paired interval excludes zero.",
          "- Tree-model hyper-parameters were not tuned on the outcome (except the single tree), so a better-tuned forest could do somewhat better.",
          "- Ridge Cox predictions are read from analysis/outputs/fm_<cohort>/oof_predictions.csv (same splits)."]
    (out / f"RESULTS_models_{a.cohort}.md").write_text("\n".join(L), encoding="utf-8")
    print(f"\nWrote {out}/\n")
    print("\n".join(L[L.index('## Discrimination (out-of-fold)'):]))


if __name__ == "__main__":
    main()
