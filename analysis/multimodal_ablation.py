#!/usr/bin/env python
"""Multimodal ablation on TCIA NSCLC Radiogenomics: clinical / imaging / omics.

Inputs (data/real/radiogenomics/): clinical.csv, omics.csv, radiomics.csv
  (made by scripts/build_radiogenomics_tables.py and
   scripts/extract_radiogenomics_radiomics.py)

Blocks
  clinical  age, sex, smoking, histology, pathological T and N stage, grade
  imaging   the 8 radiomic features (same code as for Lung1)
  omics     EGFR / KRAS / ALK status + gene-signature scores

Same protocol as docs/EVAL_PROTOCOL.md: repeated stratified CV, everything
fitted inside training folds, patient-level bootstrap, paired differences.
All models are evaluated on the SAME patients (those having every block used).

Usage:
  python analysis/multimodal_ablation.py
  python analysis/multimodal_ablation.py --no-imaging    # fallback if SEG extraction is unavailable
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oncotwin.survival_eval import (  # noqa: E402
    DEFAULT_ALPHAS, bootstrap_metrics, concordance_index, cross_validate, fit_model, permutation_importance_cv,
)

CLIN_CATS = ["sex", "smoking", "histology", "path_t", "path_n", "grade"]
OMICS_CATS = ["egfr", "kras", "alk"]
ALL_CATS = CLIN_CATS + OMICS_CATS
DAYS_PER_MONTH = 365.25 / 12


def dummies(df, cols):
    parts = []
    for c in cols:
        if c in df:
            col = df[c].astype(str).str.strip().str.lower().replace({"nan": "unknown", "": "unknown"})
            parts.append(pd.get_dummies(col, prefix=c, dtype=float))
    return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=df.index)


def build_blocks(df, rad_cols, sig_cols):
    clin = pd.concat([pd.to_numeric(df["age"], errors="coerce").rename("age"), dummies(df, CLIN_CATS)], axis=1)
    omics = pd.concat([dummies(df, OMICS_CATS), df[sig_cols].apply(pd.to_numeric, errors="coerce")], axis=1)
    blocks = {"clinical": clin, "omics": omics}
    if rad_cols:
        blocks["imaging"] = df[rad_cols].apply(pd.to_numeric, errors="coerce")
    return blocks


def variable_of(name):
    for c in ALL_CATS:
        if name.startswith(c + "_"):
            return c
    return name


def fmt(v, ci):
    return f"{v:.3f} ({ci[0]:.3f} to {ci[1]:.3f})"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="data/real/radiogenomics")
    ap.add_argument("--out", default="analysis/outputs/radiogenomics")
    ap.add_argument("--no-imaging", action="store_true")
    ap.add_argument("--exclude-inconsistent", action="store_true",
                    help="drop patients whose recorded Time to Death contradicts the dates")
    ap.add_argument("--time-source", choices=["primary", "dates"], default="primary",
                    help="primary = file's Time to Death for deaths, dates for alive; dates = dates for everyone")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--importance-repeats", type=int, default=3)
    ap.add_argument("--horizons-months", type=float, nargs="+", default=[24, 36])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--permutations", type=int, default=0,
                    help="label-permutation test: re-run the whole CV with survival shuffled this many times (e.g. 200)")
    ap.add_argument("--perm-repeats", type=int, default=None, help="CV repeats inside each permutation (default: same as --repeats)")
    a = ap.parse_args(argv)

    d, out = Path(a.dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clin = pd.read_csv(d / "clinical.csv")
    om = pd.read_csv(d / "omics.csv")
    df = clin.merge(om, on="PatientID", how="inner")
    rad_cols = []
    if not a.no_imaging:
        rad = pd.read_csv(d / "radiomics.csv")
        rad_cols = [c for c in rad.columns if c != "PatientID" and not c.startswith(("qa_", "diagnostics_"))]
        df = df.merge(rad[["PatientID"] + rad_cols], on="PatientID", how="inner")
    n_inconsistent = 0
    if a.time_source == "dates":
        df["time_days"] = df["time_dates"]
    if a.exclude_inconsistent and "time_check" in df:
        n_inconsistent = int((df["time_check"] == "mismatch").sum())
        df = df[df["time_check"] != "mismatch"]
    df = df.dropna(subset=["time_days", "event"])
    df = df[df["time_days"] > 0].reset_index(drop=True)
    sig_cols = [c for c in om.columns if c.startswith("sig_")]
    time, event = df["time_days"].to_numpy(float), df["event"].to_numpy(int).astype(bool)
    n, ev = len(df), int(event.sum())
    print(f"cohort: {n} patients with all blocks and valid survival; {ev} deaths ({ev / n:.0%})")
    if n < 30 or ev < 8:
        sys.exit("Too few patients or events for a meaningful analysis. Check the input files.")

    blocks = build_blocks(df, rad_cols, sig_cols)
    spec = {"clinical": ["clinical"], "omics": ["omics"], "clinical+omics": ["clinical", "omics"]}
    if rad_cols:
        spec.update({"imaging": ["imaging"], "clinical+imaging": ["clinical", "imaging"],
                     "clinical+imaging+omics": ["clinical", "imaging", "omics"]})
    designs = {}
    for name, parts in spec.items():
        X = pd.concat([blocks[p] for p in parts], axis=1)
        designs[name] = (X.to_numpy(float), list(X.columns))

    risk, fold_c = {}, {}
    for name, (X, _) in designs.items():
        print(f"cross-validating {name} ({X.shape[1]} features) ...", flush=True)
        cv = cross_validate(X, time, event, DEFAULT_ALPHAS, a.folds, a.repeats, seed=a.seed)
        risk[name] = cv["oof_lp"].mean(axis=0)
        fold_c[name] = cv["fold_c"]

    horizons = [m * DAYS_PER_MONTH for m in a.horizons_months]
    wanted = [("clinical+imaging", "clinical"), ("clinical+omics", "clinical"), ("omics", "clinical"),
              ("clinical+imaging+omics", "clinical+imaging"), ("clinical+imaging+omics", "clinical+omics"),
              ("clinical+imaging+omics", "clinical")]
    pairs = [p for p in wanted if p[0] in risk and p[1] in risk]
    boot = bootstrap_metrics(time, event, risk, horizons, a.bootstrap, a.seed, pairs)

    perm = None
    if a.permutations > 0:
        print(f"permutation test: {a.permutations} shuffles of the survival outcome ...", flush=True)
        prng = np.random.default_rng(a.seed + 999)
        reps = a.perm_repeats or a.repeats
        null = {m: [] for m in designs}
        for k in range(a.permutations):
            idx = prng.permutation(n)
            tp, ep = time[idx], event[idx]
            for m, (Xm, _) in designs.items():
                cvp = cross_validate(Xm, tp, ep, DEFAULT_ALPHAS, a.folds, reps, seed=a.seed)
                null[m].append(concordance_index(tp, ep, cvp["oof_lp"].mean(axis=0)))
            if (k + 1) % 20 == 0:
                print(f"  {k + 1}/{a.permutations}", flush=True)
        perm = {}
        for m in designs:
            v, obs = np.array(null[m]), boot["models"][m]["c"]
            perm[m] = {"observed": obs, "null_mean": float(v.mean()), "null_sd": float(v.std()),
                       "null_lo": float(np.percentile(v, 2.5)), "null_hi": float(np.percentile(v, 97.5)),
                       "p_above": float((1 + (v >= obs).sum()) / (len(v) + 1)),
                       "p_below": float((1 + (v <= obs).sum()) / (len(v) + 1))}

    best = list(designs)[-1] if rad_cols else "clinical+omics"
    X, feat = designs[best]
    groups = {}
    for i, nm in enumerate(feat):
        groups.setdefault(variable_of(nm), []).append(i)
    print(f"permutation importance ({best}) ...", flush=True)
    raw = permutation_importance_cv(X, time, event, groups, DEFAULT_ALPHAS, a.folds, a.importance_repeats, seed=a.seed)
    imp = sorted(({"variable": g, "mean_c_drop": v[0], "sd_over_folds": v[1]} for g, v in raw.items()),
                 key=lambda r: -r["mean_c_drop"])
    pd.DataFrame(imp).to_csv(out / "feature_importance.csv", index=False)
    fm = fit_model(X, time, event, DEFAULT_ALPHAS, seed=a.seed)
    pd.DataFrame({"feature": np.array(feat)[fm.prep.keep_], "coef_standardised": fm.cox.coef_}).to_csv(
        out / "final_model_coefficients.csv", index=False)

    res = {"config": vars(a) | {"n_patients": n, "n_events": ev, "signatures": sig_cols},
           "cv_fold_c_mean": {m: float(np.nanmean(v)) for m, v in fold_c.items()},
           "bootstrap": boot, "permutation": perm, "importance": imp, "importance_model": best,
           "horizons_months": a.horizons_months}
    (out / "results.json").write_text(json.dumps(res, indent=2))

    L = [f"# Multimodal ablation: TCIA NSCLC Radiogenomics (R01 cohort)", "",
         f"{n} patients with every data block used, {ev} deaths. Overall survival from surgery. "
         f"Repeated {a.folds}-fold CV x {a.repeats}; {a.bootstrap} bootstrap resamples; 95% percentile intervals. "
         "All models are evaluated on the same patients.",
         f"Survival-time source: {a.time_source}; patients with inconsistent time records excluded: "
         f"{'yes (' + str(n_inconsistent) + ')' if a.exclude_inconsistent else 'no'}.", "",
         "**Small sample: intervals are wide; differences below are not established unless the interval excludes zero.**", "",
         "## Discrimination (out-of-fold)", "",
         "| Model | C-index (95% CI) | " + " | ".join(f"AUC {int(h)} mo (95% CI)" for h in a.horizons_months) + " |",
         "|---|---|" + "---|" * len(horizons)]
    for m, r in boot["models"].items():
        L.append(f"| {m} | {fmt(r['c'], r['c_ci'])} | " + " | ".join(fmt(x, c) for x, c in zip(r["auc"], r["auc_ci"])) + " |")
    L += ["", "## Paired C-index differences", "", "| Comparison | Delta C (95% CI) | CI excludes 0 |", "|---|---|---|"]
    for k, v in boot["pairs"].items():
        L.append(f"| {k} | {fmt(v['delta'], v['ci'])} | {'yes' if v['excludes_zero'] else 'no'} |")
    if perm:
        L += ["", f"## Permutation test ({a.permutations} shuffles of the survival outcome)", "",
              "Whole pipeline re-run on shuffled outcomes: what C-index does pure noise give with THIS data, these features and this many deaths?", "",
              "| Model | Observed C | Noise: mean (95% range) | p (noise this high or higher) | p (noise this low or lower) |",
              "|---|---|---|---|---|"]
        for m, r in perm.items():
            L.append(f"| {m} | {r['observed']:.3f} | {r['null_mean']:.3f} ({r['null_lo']:.3f} to {r['null_hi']:.3f}) | "
                     f"{r['p_above']:.3f} | {r['p_below']:.3f} |")
    L += ["", f"## Variable importance ({best}, permutation on held-out folds)", "",
          "| Variable | Mean C-index drop | SD over folds |", "|---|---|---|"]
    for r in imp[:12]:
        L.append(f"| {r['variable']} | {r['mean_c_drop']:.4f} | {r['sd_over_folds']:.4f} |")
    L += ["", "## Notes", "",
          "- Signature scores are the mean per-gene z-score over the listed genes (z-scored across patients, NaN expression treated as 0). "
          "They are unsupervised (no outcome information) but use all patients' expression.",
          f"- Signatures used: {sorted(set(sig_cols))}. Their gene lists are in analysis/signatures.csv: they are PLACEHOLDERS until replaced with the supervisor's lists, and 'rsi_placeholder' is a plain mean of 10 genes, not the published radiosensitivity index formula."]
    (out / "RESULTS_radiogenomics.md").write_text("\n".join(L))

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
    print((out / "RESULTS_radiogenomics.md").read_text())


if __name__ == "__main__":
    main()
