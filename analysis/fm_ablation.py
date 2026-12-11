#!/usr/bin/env python
"""Foundation-model features vs volume, handcrafted radiomics, clinical (and omics).

Frozen encoder features released by the authors (4096 per patient) are reduced by PCA INSIDE
each training fold, then fed to a ridge Cox model, under the same frozen repeated CV,
bootstrap and paired comparisons as the handcrafted analyses (docs/EVAL_PROTOCOL.md).

Blocks
  volume       tumour volume only (the baseline every imaging model must beat)
  clinical     lung1: age, sex, T/N/M stage, overall stage, histology
               radio: age, sex, smoking, histology, pathological T and N stage, grade
  handcrafted  the 8 radiomic features from our own code
  fm           the 4096 foundation-model features -> in-fold standardisation + PCA(k)
  omics        radio only: EGFR/KRAS/ALK status + gene-set scores

Inputs: data/real/fm_features_<cohort>.csv (from scripts/check_released_features.py; IDs and
features only) plus the clinical / radiomics / omics tables of the earlier analyses.

Usage (repo root, .venv active):
  python analysis/fm_ablation.py --cohort lung1
  python analysis/fm_ablation.py --cohort radio --permutations 100 --perm-repeats 3
  python analysis/fm_ablation.py --cohort lung1 --pca 5        # robustness (also 20)
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from oncotwin.survival_eval import (  # noqa: E402
    DEFAULT_ALPHAS, BlockPreprocessor, PCABlock, bootstrap_metrics, calibration_table,
    concordance_index, cross_validate, make_splits,
)
import multimodal_ablation as mm  # noqa: E402
import survival_ablation as sa  # noqa: E402

DAYS_PER_MONTH = 365.25 / 12
DEFAULTS = {
    "lung1": {"clinical": "data/real/clinical.csv", "radiomics": "data/real/radiomics.csv",
              "fm": "data/real/fm_features_lung1.csv", "omics": None, "horizons": [12, 24, 36]},
    "radio": {"clinical": "data/real/radiogenomics/clinical.csv", "radiomics": "data/real/radiogenomics/radiomics.csv",
              "fm": "data/real/fm_features_radio.csv", "omics": "data/real/radiogenomics/omics.csv", "horizons": [24, 36]},
}
PRIMARY_FOR_CALIBRATION = ["volume", "clinical", "fm", "clinical+fm"]


def fmt(v, ci):
    return f"{v:.3f} ({ci[0]:.3f} to {ci[1]:.3f})"


def load_cohort(a):
    d = DEFAULTS[a.cohort]
    clin = pd.read_csv(a.clinical or d["clinical"])
    rad = pd.read_csv(a.radiomics or d["radiomics"])
    fm = pd.read_csv(a.fm or d["fm"])
    fm_cols = sorted((c for c in fm.columns if c.startswith("pred_")), key=lambda c: int(c.split("_")[1]))
    hand_cols = [c for c in rad.columns if c != "PatientID" and not c.startswith(("qa_", "diagnostics_"))]
    df = clin.merge(rad[["PatientID"] + hand_cols], on="PatientID").merge(fm[["PatientID"] + fm_cols], on="PatientID")
    sig_cols = []
    if a.cohort == "radio":
        om = pd.read_csv(a.omics or d["omics"])
        sig_cols = [c for c in om.columns if c.startswith("sig_")]
        df = df.merge(om[["PatientID"] + sig_cols], on="PatientID")
        if a.time_source == "dates":
            df["time_days"] = df["time_dates"]
        if a.exclude_inconsistent and "time_check" in df:
            df = df[df["time_check"] != "mismatch"]
    n_before = len(df)
    df = df.dropna(subset=["time_days", "event"])
    df = df[df["time_days"] > 0]
    if a.centroids:
        cen = pd.read_csv(a.centroids)[["PatientID", "n_components"]]
        df = df.merge(cen, on="PatientID", how="left")
        if df["n_components"].isna().any():
            raise SystemExit(f"{int(df['n_components'].isna().sum())} patients have no entry in {a.centroids}: "
                             "compute the missing centroids first (scripts/compute_centroids.py).")
        df = df[df["n_components"] <= a.max_components]
    df = df.sort_values("PatientID").reset_index(drop=True)      # fixed order -> reproducible frozen splits
    return df, fm_cols, hand_cols, sig_cols, n_before


def build_blocks(df, cohort, fm_cols, hand_cols, sig_cols):
    if cohort == "lung1":
        xc, names = sa.clinical_matrix(df)
        clinical = pd.DataFrame(xc, columns=names)
    else:
        clinical = pd.concat([pd.to_numeric(df["age"], errors="coerce").rename("age"), mm.dummies(df, mm.CLIN_CATS)], axis=1)
    blocks = {"volume": df[["oncotwin_volume_cm3"]].astype(float).reset_index(drop=True),
              "clinical": clinical.reset_index(drop=True),
              "handcrafted": df[hand_cols].astype(float).reset_index(drop=True),
              "fm": df[fm_cols].astype(float).reset_index(drop=True)}
    if cohort == "radio":
        blocks["omics"] = pd.concat([mm.dummies(df, mm.OMICS_CATS), df[sig_cols].apply(pd.to_numeric, errors="coerce")],
                                    axis=1).reset_index(drop=True)
    return blocks


def model_specs(cohort):
    spec = {"volume": ["volume"], "clinical": ["clinical"], "handcrafted": ["handcrafted"], "fm": ["fm"],
            "clinical+volume": ["clinical", "volume"], "clinical+handcrafted": ["clinical", "handcrafted"],
            "clinical+fm": ["clinical", "fm"]}
    if cohort == "radio":
        spec.update({"omics": ["omics"], "clinical+omics": ["clinical", "omics"],
                     "clinical+fm+omics": ["clinical", "fm", "omics"]})
    return spec


PAIRS = [("fm", "volume"), ("handcrafted", "volume"), ("fm", "handcrafted"), ("fm", "clinical"),
         ("clinical+fm", "clinical"), ("clinical+fm", "clinical+volume"), ("clinical+handcrafted", "clinical"),
         ("clinical+fm", "clinical+handcrafted"), ("clinical+omics", "clinical"), ("clinical+fm+omics", "clinical+fm")]


def design(blocks, parts, k):
    mats, spec, start = [], [], 0
    for b in parts:
        m = blocks[b].to_numpy(float)
        spec.append({"cols": list(range(start, start + m.shape[1])), "kind": "pca" if b == "fm" else "std", "k": k})
        mats.append(m)
        start += m.shape[1]
    return np.hstack(mats), spec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", choices=["lung1", "radio"], required=True)
    ap.add_argument("--pca", type=int, default=10, help="PCA components (pre-specified main analysis: 10; robustness 5 and 20)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--horizons-months", type=float, nargs="+", default=None)
    ap.add_argument("--calib-month", type=float, default=24)
    ap.add_argument("--permutations", type=int, default=0)
    ap.add_argument("--perm-repeats", type=int, default=3)
    ap.add_argument("--clinical"); ap.add_argument("--radiomics"); ap.add_argument("--fm"); ap.add_argument("--omics")
    ap.add_argument("--centroids", help="centroids CSV with n_components; with --max-components restricts to single-lesion masks")
    ap.add_argument("--max-components", type=int, default=1)
    ap.add_argument("--time-source", choices=["primary", "dates"], default="primary")
    ap.add_argument("--exclude-inconsistent", action="store_true")
    ap.add_argument("--splits-file", default=None, help="frozen splits CSV: loaded if it exists, otherwise written")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    out = Path(a.out or f"analysis/outputs/fm_{a.cohort}")
    out.mkdir(parents=True, exist_ok=True)
    df, fm_cols, hand_cols, sig_cols, n_before = load_cohort(a)
    time, event = df["time_days"].to_numpy(float), df["event"].to_numpy(int).astype(bool)
    n, ev = len(df), int(event.sum())
    print(f"cohort {a.cohort}: {n} patients with every block and valid survival ({ev} deaths); {len(fm_cols)} foundation-model features")
    if n < 30 or ev < 8:
        sys.exit("Too few patients or events. Check the input files.")

    # ---- frozen splits ----
    sp_path = Path(a.splits_file) if a.splits_file else out / "splits.csv"
    if sp_path.exists():
        sp = pd.read_csv(sp_path).set_index("PatientID").reindex(df["PatientID"])
        if sp.isna().any().any():
            sys.exit(f"{sp_path} does not cover every patient of this cohort; delete it to regenerate.")
        splits = sp.to_numpy(int).T
        print(f"loaded frozen splits from {sp_path}")
    else:
        splits = make_splits(event, a.folds, a.repeats, a.seed)
        pd.DataFrame(splits.T, columns=[f"repeat_{r}" for r in range(len(splits))]).assign(PatientID=df["PatientID"]) \
            [["PatientID"] + [f"repeat_{r}" for r in range(len(splits))]].to_csv(sp_path, index=False)
        print(f"wrote frozen splits to {sp_path}")

    blocks = build_blocks(df, a.cohort, fm_cols, hand_cols, sig_cols)
    pc = PCABlock(a.pca).fit(blocks["fm"].to_numpy(float))
    print(f"first {len(pc.explained_ratio_)} principal components explain {100 * pc.explained_ratio_.sum():.1f}% of the feature variance "
          "(descriptive, uses no outcomes)")
    specs = model_specs(a.cohort)
    horizons_m = a.horizons_months or DEFAULTS[a.cohort]["horizons"]
    horizons = [m * DAYS_PER_MONTH for m in horizons_m]
    calib_h = a.calib_month * DAYS_PER_MONTH

    designs = {name: design(blocks, parts, a.pca) for name, parts in specs.items()}
    risk, surv_pred, fold_c = {}, {}, {}
    for name, (X, spec) in designs.items():
        print(f"cross-validating {name} ({X.shape[1]} columns) ...", flush=True)
        cv = cross_validate(X, time, event, DEFAULT_ALPHAS, seed=a.seed, horizons=[calib_h], splits=splits,
                            prep_factory=lambda spec=spec: BlockPreprocessor(spec))
        risk[name] = cv["oof_lp"].mean(axis=0)
        surv_pred[name] = cv["oof_surv"][calib_h].mean(axis=0)
        fold_c[name] = cv["fold_c"]

    pairs = [p for p in PAIRS if p[0] in risk and p[1] in risk]
    boot = bootstrap_metrics(time, event, risk, horizons, a.bootstrap, a.seed, pairs)

    perm = None
    if a.permutations > 0:
        print(f"permutation test: {a.permutations} shuffles of the survival outcome ...", flush=True)
        prng = np.random.default_rng(a.seed + 999)
        reps = max(1, min(a.perm_repeats, len(splits)))
        null = {m: [] for m in designs}
        for k in range(a.permutations):
            idx = prng.permutation(n)
            tp, ep = time[idx], event[idx]
            for m, (X, spec) in designs.items():
                cvp = cross_validate(X, tp, ep, DEFAULT_ALPHAS, seed=a.seed, splits=splits[:reps],
                                     prep_factory=lambda spec=spec: BlockPreprocessor(spec))
                null[m].append(concordance_index(tp, ep, cvp["oof_lp"].mean(axis=0)))
            if (k + 1) % 10 == 0:
                print(f"  {k + 1}/{a.permutations}", flush=True)
        perm = {}
        for m in designs:
            v, obs = np.array(null[m]), boot["models"][m]["c"]
            perm[m] = {"observed": obs, "null_mean": float(v.mean()), "null_sd": float(v.std()),
                       "null_lo": float(np.percentile(v, 2.5)), "null_hi": float(np.percentile(v, 97.5)),
                       "p_above": float((1 + (v >= obs).sum()) / (len(v) + 1))}

    calib = {m: calibration_table(time, event, surv_pred[m], calib_h, seed=a.seed) for m in PRIMARY_FOR_CALIBRATION if m in risk}

    # ---- saved predictions: every table and figure can be regenerated from these ----
    oof = pd.DataFrame({"PatientID": df["PatientID"], "time_days": time, "event": event.astype(int)})
    for m in risk:
        oof[f"risk_{m}"] = risk[m]
        oof[f"surv{int(a.calib_month)}m_{m}"] = surv_pred[m]
    oof.to_csv(out / "oof_predictions.csv", index=False)

    res = {"config": {**vars(a), "n_patients": n, "n_events": ev, "n_before_filters": n_before,
                      "pca_components": int(len(pc.explained_ratio_)), "pca_variance_explained": float(pc.explained_ratio_.sum()),
                      "python": platform.python_version(), "numpy": np.__version__},
           "cv_fold_c_mean": {m: float(np.nanmean(v)) for m, v in fold_c.items()},
           "bootstrap": boot, "permutation": perm, "calibration": calib, "horizons_months": horizons_m}
    (out / "results.json").write_text(json.dumps(res, indent=2))

    L = [f"# Foundation-model features: {a.cohort}", "",
         f"{n} patients, {ev} deaths. Frozen encoder features (released by the authors) -> in-fold standardisation + PCA({a.pca}) -> ridge Cox. "
         f"Repeated {a.folds}-fold CV x {len(splits)} on frozen splits ({sp_path.name}); {boot['n_boot']} bootstrap resamples; 95% percentile intervals. "
         "All models are evaluated on the same patients.", "",
         f"The first {len(pc.explained_ratio_)} principal components explain {100 * pc.explained_ratio_.sum():.1f}% of the feature variance.", "",
         "## Discrimination (out-of-fold)", "",
         "| Model | C-index (95% CI) | " + " | ".join(f"AUC {int(h)} mo (95% CI)" for h in horizons_m) + " |",
         "|---|---|" + "---|" * len(horizons_m)]
    for m, r in boot["models"].items():
        L.append(f"| {m} | {fmt(r['c'], r['c_ci'])} | " + " | ".join(fmt(x, c) for x, c in zip(r["auc"], r["auc_ci"])) + " |")
    L += ["", "## Paired C-index differences", "", "| Comparison | Delta C (95% CI) | CI excludes 0 |", "|---|---|---|"]
    for k, v in boot["pairs"].items():
        L.append(f"| {k} | {fmt(v['delta'], v['ci'])} | {'yes' if v['excludes_zero'] else 'no'} |")
    if perm:
        L += ["", f"## Permutation test ({a.permutations} shuffles, {reps} CV repeats each)", "",
              "| Model | Observed C | Noise: mean (95% range) | p (noise this high or higher) |", "|---|---|---|---|"]
        for m, r in perm.items():
            L.append(f"| {m} | {r['observed']:.3f} | {r['null_mean']:.3f} ({r['null_lo']:.3f} to {r['null_hi']:.3f}) | {r['p_above']:.3f} |")
    L += ["", f"## Calibration at {int(a.calib_month)} months", ""]
    for m, c in calib.items():
        L += [f"**{m}** (mean absolute calibration error {c['mean_abs_calibration_error']:.3f})", "",
              "| Group | n | events | Predicted | Observed KM (95% CI) |", "|---|---|---|---|---|"]
        for i, b in enumerate(c["bins"], 1):
            L.append(f"| {i} | {b['n']} | {b['events']} | {b['mean_predicted']:.3f} | {b['observed_km']:.3f} ({b['obs_ci'][0]:.3f} to {b['obs_ci'][1]:.3f}) |")
        L.append("")
    L += ["## Notes", "",
          "- Foundation-model features are the authors' released encoder features; their outcome and prediction columns were removed before this analysis.",
          "- PCA, scaling, imputation and the Cox penalty are fitted on training folds only.",
          f"- Pre-specified: PCA({a.pca}) in the main analysis; 5 and 20 are robustness checks.",
          f"- Survival-time source: {a.time_source}; inconsistent records excluded: {'yes' if a.exclude_inconsistent else 'no'}; "
          f"single-lesion restriction: {'yes (<= ' + str(a.max_components) + ' component)' if a.centroids else 'no'}."]
    (out / f"RESULTS_fm_{a.cohort}.md").write_text("\n".join(L))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(boot["models"])
    fig, ax = plt.subplots(figsize=(7, 1.5 + 0.4 * len(names)))
    for i, m in enumerate(names):
        c, (lo, hi) = boot["models"][m]["c"], boot["models"][m]["c_ci"]
        ax.errorbar(c, i, xerr=[[c - lo], [hi - c]], fmt="o", capsize=4)
    ax.axvline(0.5, ls="--", c="grey"); ax.set_yticks(range(len(names)), names); ax.invert_yaxis()
    ax.set_xlabel("C-index (95% bootstrap CI); dashed = chance")
    fig.tight_layout(); fig.savefig(out / "cindex_ci.png", dpi=200); plt.close(fig)
    print(f"\nWrote results to {out}/\n")
    print((out / f"RESULTS_fm_{a.cohort}.md").read_text())


if __name__ == "__main__":
    main()
