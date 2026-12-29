#!/usr/bin/env python
"""Late fusion (stacked risk scores) vs the early fusion used so far.

Early fusion = one Cox model on the concatenated features (already in fm_ablation.py).
Late fusion  = one Cox model per block (clinical, volume, FM), then combine the block risk scores:
  late_mean   average of the standardised block scores (no extra fitting)
  late_stack  a small ridge Cox (alpha=1) on the block scores. The stacker is trained on INNER out-of-fold
              scores of the training fold, so it never sees scores from models that were fitted on the same patients.
Everything is evaluated out-of-fold on the frozen splits with the same paired bootstrap.

Usage: python analysis/extension/late_fusion.py --cohort lung1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import common as C
from oncotwin.survival_eval import BlockPreprocessor, CoxRidge, bootstrap_metrics, fit_model

COMBOS = {"clinical+volume": ["clinical", "volume"], "clinical+fm": ["clinical", "fm"], "clinical+volume+fm": ["clinical", "volume", "fm"]}


def block_fit(blocks, b, k, idx_tr, time, event, seed):
    X, spec, _ = C.design(blocks, [b], k)
    return X, fit_model(X[idx_tr], time[idx_tr], event[idx_tr], seed=seed, prep_factory=lambda: BlockPreprocessor(spec))


def late_cv(blocks, parts, k, time, event, splits, seed, inner=5):
    n = len(time)
    mean_oof, stack_oof = np.zeros((len(splits), n)), np.zeros((len(splits), n))
    for r in range(len(splits)):
        for f in np.unique(splits[r]):
            te, tr = np.where(splits[r] == f)[0], np.where(splits[r] != f)[0]
            Ztr, Zte, Zin = [], [], []
            for b in parts:
                X, m = block_fit(blocks, b, k, tr, time, event, seed + r)
                ltr, lte = m.predict(X[tr]), m.predict(X[te])
                sd = ltr.std() or 1.0
                Zte.append((lte - ltr.mean()) / sd)
                # inner out-of-fold scores of the training patients (for the stacker)
                inn = np.zeros(len(tr))
                for itr, iva in StratifiedKFold(inner, shuffle=True, random_state=seed + r).split(tr, event[tr]):
                    mi = fit_model(X[tr][itr], time[tr][itr], event[tr][itr], seed=seed, prep_factory=lambda: BlockPreprocessor(C.design(blocks, [b], k)[1]))
                    inn[iva] = mi.predict(X[tr][iva])
                Zin.append((inn - inn.mean()) / (inn.std() or 1.0))
            Zte, Zin = np.array(Zte).T, np.array(Zin).T
            mean_oof[r, te] = Zte.mean(axis=1)
            st = CoxRidge(1.0).fit(Zin, time[tr], event[tr])
            stack_oof[r, te] = C.standardise_oof(st.predict(Zin), st.predict(Zte))
    return mean_oof.mean(axis=0), stack_oof.mean(axis=0)


def main(argv=None):
    ap = C.add_cohort_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--combos", nargs="+", default=list(COMBOS), choices=list(COMBOS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out or C.ROOT / f"analysis/outputs/late_fusion_{a.cohort}"); out.mkdir(parents=True, exist_ok=True)
    df, time, event, blocks, splits = C.load_everything(a)
    if a.repeats:
        splits = splits[: a.repeats]
    horizons_m = a.horizons_months or C.fa.DEFAULTS[a.cohort]["horizons"]
    horizons = [m * C.DAYS_PER_MONTH for m in horizons_m]
    cox = pd.read_csv(C.fm_dir(a) / "oof_predictions.csv").set_index("PatientID").reindex(df["PatientID"])
    risk, pairs = {}, []
    for name in a.combos:
        print(f"  {name}", flush=True)
        mean_r, stack_r = late_cv(blocks, COMBOS[name], a.pca, time, event, splits, a.seed)
        risk[f"late_mean|{name}"], risk[f"late_stack|{name}"] = mean_r, stack_r
        if f"risk_{name}" in cox and not cox[f"risk_{name}"].isna().any():
            risk[f"early|{name}"] = cox[f"risk_{name}"].to_numpy(float)
            pairs += [(f"late_mean|{name}", f"early|{name}"), (f"late_stack|{name}", f"early|{name}")]
        pairs.append((f"late_stack|{name}", f"late_mean|{name}"))
    for b in ("volume", "clinical+volume"):
        if f"risk_{b}" in cox:
            risk[f"early|{b}"] = cox[f"risk_{b}"].to_numpy(float)
    for name in a.combos:
        if "fm" in name and "early|clinical+volume" in risk:
            pairs += [(f"late_stack|{name}", "early|clinical+volume"), (f"late_mean|{name}", "early|clinical+volume")]
    pairs = list(dict.fromkeys(pairs))
    boot = bootstrap_metrics(time, event, risk, horizons, a.bootstrap, a.seed, pairs)
    pd.DataFrame({"PatientID": df["PatientID"], "time_days": time, "event": event.astype(int), **{f"risk_{m}": v for m, v in risk.items()}}
                 ).to_csv(out / "oof_predictions.csv", index=False)
    (out / "results.json").write_text(json.dumps({"config": vars(a), "bootstrap": boot}, indent=2, default=float))
    L = [f"# Late vs early fusion: {a.cohort}", "", f"{len(df)} patients, {int(event.sum())} deaths; frozen splits ({len(splits)} repeats), paired bootstrap ({boot['n_boot']}).", "",
         "| Model | C-index (95% CI) | " + " | ".join(f"AUC {int(h)} mo" for h in horizons_m) + " |", "|---|---|" + "---|" * len(horizons_m)]
    L += [C.table_row(m.replace("|", " / "), r, horizons_m) for m, r in boot["models"].items()]
    L += ["", "## Paired differences (positive = first better)", "", "| Comparison | Delta C (95% CI) | CI excludes 0 |", "|---|---|---|"]
    L += [f"| {k.replace('|', ' / ')} | {v['delta']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f}) | {'yes' if v['excludes_zero'] else 'no'} |" for k, v in boot["pairs"].items()]
    (out / "RESULTS_late_fusion.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L)); print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
