#!/usr/bin/env python
"""Freeze the Lung1 models and apply them, unchanged, to NSCLC Radiogenomics (true external validation).

Step 1  Fit volume / handcrafted / foundation-model (PCA + ridge Cox) models on ALL of Lung1. Nothing from
        Radiogenomics is used for fitting, scaling, PCA or alpha. Apply to Radiogenomics and report C-index and
        time-dependent AUC with a paired bootstrap (no cross-validation is needed: it is external data).
Step 2  Add the frozen FM score (one extra column) to the Radiogenomics clinical block and compare
        clinical vs clinical+frozen_fm under the frozen Radiogenomics CV splits.

Caveat to report: the endpoints differ (Lung1: overall survival from start of radiotherapy; Radiogenomics: from
surgery), and the scanners/protocols differ, so a drop in performance is expected and is itself a finding.
Handcrafted radiomics are used only if both files share the same columns.

Usage: python analysis/extension/transfer.py     (paths default to data/real/..., like fm_ablation.py)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import common as C
from oncotwin.survival_eval import BlockPreprocessor, bootstrap_metrics, fit_model


def ns(cohort, **kw):
    d = dict(cohort=cohort, clinical=None, radiomics=None, fm=None, omics=None, time_source="primary",
             exclude_inconsistent=False, centroids=None, max_components=1)
    d.update(kw)
    return SimpleNamespace(**d)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lung1-clinical"); ap.add_argument("--lung1-radiomics"); ap.add_argument("--lung1-fm")
    ap.add_argument("--radio-clinical"); ap.add_argument("--radio-radiomics"); ap.add_argument("--radio-fm"); ap.add_argument("--radio-omics")
    ap.add_argument("--radio-fm-dir", default=None, help="folder with Radiogenomics splits.csv from fm_ablation.py")
    ap.add_argument("--pca", type=int, default=10)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--out", default=str(C.ROOT / "analysis/outputs/transfer_lung1_to_radio"))
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    la = ns("lung1", clinical=a.lung1_clinical, radiomics=a.lung1_radiomics, fm=a.lung1_fm)
    ra = ns("radio", clinical=a.radio_clinical, radiomics=a.radio_radiomics, fm=a.radio_fm, omics=a.radio_omics)
    dl, fl, hl, sl, _ = C.fa.load_cohort(la)
    dr, fr, hr, sr, _ = C.fa.load_cohort(ra)
    bl, br = C.fa.build_blocks(dl, "lung1", fl, hl, sl), C.fa.build_blocks(dr, "radio", fr, hr, sr)
    common_fm = [c for c in fl if c in set(fr)]
    common_hand = [c for c in hl if c in set(hr)]
    print(f"Lung1 n={len(dl)} deaths={int(dl['event'].sum())}; Radiogenomics n={len(dr)} deaths={int(dr['event'].sum())}; "
          f"shared FM cols {len(common_fm)}, shared handcrafted cols {len(common_hand)}")
    tl, el = dl["time_days"].to_numpy(float), dl["event"].to_numpy(int).astype(bool)
    tr_, er = dr["time_days"].to_numpy(float), dr["event"].to_numpy(int).astype(bool)

    feats = {"volume": ("volume", bl["volume"], br["volume"]),
             "fm": ("fm", bl["fm"][common_fm], br["fm"][common_fm])}
    if len(common_hand) >= 5:
        feats["handcrafted"] = ("handcrafted", bl["handcrafted"][common_hand], br["handcrafted"][common_hand])
    risk, frozen_alpha = {}, {}
    for name, (kind, xl, xr) in feats.items():
        Xl, Xr = xl.to_numpy(float), xr.to_numpy(float)
        spec = [{"cols": list(range(Xl.shape[1])), "kind": "pca" if kind == "fm" else "std", "k": a.pca}]
        m = fit_model(Xl, tl, el, seed=a.seed, prep_factory=lambda s=spec: BlockPreprocessor(s))   # Lung1 only
        risk[f"frozen_lung1|{name}"] = m.predict(Xr)
        frozen_alpha[name] = float(m.alpha)
    horizons_m = C.fa.DEFAULTS["radio"]["horizons"]
    horizons = [h * C.DAYS_PER_MONTH for h in horizons_m]
    pairs = [("frozen_lung1|fm", "frozen_lung1|volume")] + ([("frozen_lung1|handcrafted", "frozen_lung1|volume"), ("frozen_lung1|fm", "frozen_lung1|handcrafted")] if "handcrafted" in feats else [])
    boot = bootstrap_metrics(tr_, er, risk, horizons, a.bootstrap, a.seed, pairs)

    # step 2: frozen FM score inside the Radiogenomics clinical model, frozen Radiogenomics CV
    fmd = Path(a.radio_fm_dir) if a.radio_fm_dir else C.ROOT / "analysis/outputs/fm_radio"
    step2, boot2 = None, None
    if (fmd / "splits.csv").exists():
        sp = pd.read_csv(fmd / "splits.csv").set_index("PatientID").reindex(dr["PatientID"])
        splits = sp.to_numpy(int).T[: a.repeats] if a.repeats else sp.to_numpy(int).T
        br["frozen"] = pd.DataFrame({"frozen_fm": risk["frozen_lung1|fm"]})
        r2 = {}
        for nm, parts in {"clinical": ["clinical"], "clinical+frozen_fm": ["clinical", "frozen"]}.items():
            X, spec, _ = C.design(br, parts, a.pca)
            r2[nm] = C.cv_cox(X, spec, tr_, er, splits, a.seed)
        boot2 = bootstrap_metrics(tr_, er, r2, horizons, a.bootstrap, a.seed, [("clinical+frozen_fm", "clinical")])
    else:
        print(f"(step 2 skipped: {fmd / 'splits.csv'} not found; run fm_ablation.py --cohort radio first)")

    pd.DataFrame({"PatientID": dr["PatientID"], "time_days": tr_, "event": er.astype(int), **{f"risk_{k}": v for k, v in risk.items()}}).to_csv(out / "predictions.csv", index=False)
    (out / "results.json").write_text(json.dumps({"config": vars(a), "alphas_chosen_on_lung1": frozen_alpha, "external": boot, "step2": boot2}, indent=2, default=float))
    L = ["# Frozen Lung1 -> Radiogenomics transfer (external validation)", "",
         f"Models fitted on Lung1 only (n={len(dl)}, {int(el.sum())} deaths), applied unchanged to Radiogenomics (n={len(dr)}, {int(er.sum())} deaths). "
         f"Paired bootstrap, {boot['n_boot']} resamples. FM features used: {len(common_fm)} shared columns.", "",
         "## Step 1: frozen models on Radiogenomics", "", "| Model | C-index (95% CI) | " + " | ".join(f"AUC {int(h)} mo" for h in horizons_m) + " |", "|---|---|" + "---|" * len(horizons_m)]
    L += [C.table_row(m.replace("|", " / "), r, horizons_m) for m, r in boot["models"].items()]
    L += ["", "| Comparison | Delta C (95% CI) | CI excludes 0 |", "|---|---|---|"]
    L += [f"| {k.replace('|', ' / ')} | {v['delta']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f}) | {'yes' if v['excludes_zero'] else 'no'} |" for k, v in boot["pairs"].items()]
    if boot2:
        L += ["", "## Step 2: frozen FM score added to the Radiogenomics clinical model (frozen CV)", "", "| Model | C-index (95% CI) | " + " | ".join(f"AUC {int(h)} mo" for h in horizons_m) + " |", "|---|---|" + "---|" * len(horizons_m)]
        L += [C.table_row(m, r, horizons_m) for m, r in boot2["models"].items()]
        L += ["", "| Comparison | Delta C (95% CI) | CI excludes 0 |", "|---|---|---|"]
        L += [f"| {k} | {v['delta']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f}) | {'yes' if v['excludes_zero'] else 'no'} |" for k, v in boot2["pairs"].items()]
    L += ["", "## Caution", "", "- Different survival endpoints (from treatment vs from surgery) and different scanners: lower transfer performance is expected.",
          "- The 4096 FM columns must come from the same encoder for both cohorts; this script only checks that the column names match."]
    (out / "RESULTS_transfer.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L)); print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
