#!/usr/bin/env python
"""Explainability with SHAP and LIME for the survival models, on interpretable feature blocks.

What it does
  * For repeat 0 of the frozen CV splits, each fold's model is fitted on the training part only. The held-out
    patients are explained with SHAP (PermutationExplainer on the model's risk score) and with LIME
    (LimeTabularExplainer, regression mode). So every explanation is out-of-fold.
  * Global importance = mean |SHAP| per feature. Local examples = individual patients.
  * SHAP-vs-LIME agreement: Spearman correlation of the per-patient attribution vectors and top-3 overlap.
  * LIME slopes are multiplied by (x - training mean) so both methods are contributions on the same scale.
  * Sanity check: with --model cox (linear) SHAP and LIME must agree almost perfectly; a low agreement there
    would mean a bug, not an interesting finding.

Only interpretable blocks are explained (clinical, volume, handcrafted). Foundation-model features are PCA
components, which have no clinical meaning, so a SHAP plot on them would be decoration rather than explanation.

Usage (repo root):
  python analysis/extension/explain_shap_lime.py --cohort lung1 --model rsf --block clinical+volume
  python analysis/extension/explain_shap_lime.py --cohort lung1 --model cox --block clinical+volume   # sanity check
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
from models import LABELS, SkSurvModel
from oncotwin.survival_eval import BlockPreprocessor, CoxRidge, fit_model


class _Cox:
    """Ridge Cox on already-preprocessed columns, with the same predict() interface as SkSurvModel."""
    def __init__(self, seed): self.seed = seed
    def fit(self, X, time, event):
        from oncotwin.survival_eval import DEFAULT_ALPHAS
        fm = fit_model(X, time, event, DEFAULT_ALPHAS, self.seed, 3, None)
        self.alpha, self.cox_ = fm.alpha, fm.cox
        self.prep0 = fm.prep
        return self
    def predict(self, X): return self.cox_.predict(self.prep0.transform(X))


def spearman(a, b):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def main(argv=None):
    import shap
    from lime.lime_tabular import LimeTabularExplainer
    ap = C.add_cohort_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--model", choices=["cox", "rsf", "gbsa", "tree"], default="rsf")
    ap.add_argument("--block", default="clinical+volume", choices=["clinical", "volume", "handcrafted", "clinical+volume", "clinical+handcrafted"])
    ap.add_argument("--per-fold", type=int, default=30, help="patients explained per held-out fold")
    ap.add_argument("--background", type=int, default=50)
    ap.add_argument("--lime-samples", type=int, default=1000)
    ap.add_argument("--repeat", type=int, default=0, help="which frozen repeat to use")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    out = Path(a.out or C.ROOT / f"analysis/outputs/explain_{a.cohort}_{a.model}_{a.block.replace('+', '_')}")
    out.mkdir(parents=True, exist_ok=True)
    df, time, event, blocks, splits = C.load_everything(a)
    parts = C.fa.model_specs(a.cohort)[a.block]
    X, spec, raw_names = C.design(blocks, parts, a.pca)
    sp = splits[a.repeat]
    rng = np.random.default_rng(a.seed)

    rows_shap, rows_lime, meta = [], [], []
    for f in np.unique(sp):
        te, tr = np.where(sp == f)[0], np.where(sp != f)[0]
        prep = BlockPreprocessor(spec).fit(X[tr])
        xtr, xte = prep.transform(X[tr]), prep.transform(X[te])
        names = C.prepared_names(prep, raw_names)
        if a.model == "cox":
            fm = fit_model(xtr, time[tr], event[tr], seed=a.seed)
            predict = lambda Z, fm=fm: fm.predict(Z)  # noqa: E731
            coef = fm.cox.coef_ if hasattr(fm.cox, "coef_") else None
        else:
            m = SkSurvModel(a.model, seed=a.seed, n_jobs=a.n_jobs).fit(xtr, time[tr], event[tr])
            predict, coef = m.predict, None
        pick = rng.choice(len(te), size=min(a.per_fold, len(te)), replace=False)
        xe = xte[pick]
        bg = xtr[rng.choice(len(xtr), size=min(a.background, len(xtr)), replace=False)]
        expl = shap.PermutationExplainer(predict, bg, seed=a.seed)
        sv = expl(xe, max_evals=2 * xe.shape[1] + 1).values
        lime_x = LimeTabularExplainer(xtr, feature_names=names, mode="regression", discretize_continuous=False,
                                      random_state=a.seed)
        lv = np.zeros_like(sv)
        for i, row in enumerate(xe):
            e = lime_x.explain_instance(row, predict, num_features=len(names), num_samples=a.lime_samples)
            w = dict(e.as_map()[1])
            # LIME returns local slopes; multiply by (x - training mean) to get a contribution on SHAP's scale
            lv[i] = np.array([w.get(j, 0.0) for j in range(len(names))]) * (row - xtr.mean(0))
        rows_shap.append(pd.DataFrame(sv, columns=names)); rows_lime.append(pd.DataFrame(lv, columns=names))
        for i, p in enumerate(pick):
            d = {"PatientID": df["PatientID"].iloc[te[p]], "fold": int(f), "risk": float(predict(xe[i:i + 1])[0])}
            d.update({f"x_{n}": float(v) for n, v in zip(names, xe[i])})
            meta.append(d)
        print(f"  fold {f}: explained {len(pick)} patients", flush=True)

    # fold models can drop different columns; align by name
    SD = pd.concat(rows_shap, ignore_index=True).fillna(0.0)   # a feature dropped in one fold contributes 0 there
    LD = pd.concat(rows_lime, ignore_index=True).fillna(0.0)[SD.columns]
    names = list(SD.columns)
    S, L = SD.to_numpy(float), LD.to_numpy(float)
    shap_df = pd.DataFrame(S, columns=[f"shap_{n}" for n in names]); lime_df = pd.DataFrame(L, columns=[f"lime_{n}" for n in names])
    pd.concat([pd.DataFrame(meta), shap_df, lime_df], axis=1).to_csv(out / "local_attributions.csv", index=False)

    imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(S).mean(0), "mean_abs_lime": np.abs(L).mean(0)})
    imp["rank_shap"] = imp["mean_abs_shap"].rank(ascending=False).astype(int)
    imp["rank_lime"] = imp["mean_abs_lime"].rank(ascending=False).astype(int)
    imp = imp.sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(out / "global_importance.csv", index=False)

    per_pat = [spearman(S[i], L[i]) for i in range(len(S))]
    k = min(3, len(names))
    top = [len(set(np.argsort(-np.abs(S[i]))[:k]) & set(np.argsort(-np.abs(L[i]))[:k])) / k for i in range(len(S))]
    glob = spearman(np.abs(S).mean(0), np.abs(L).mean(0))
    agree = {"patients": len(S), "median_patient_spearman": float(np.nanmedian(per_pat)),
             "mean_top3_overlap": float(np.mean(top)), "global_rank_spearman": glob}
    (out / "agreement.json").write_text(json.dumps({"config": vars(a), "agreement": agree, "features": names}, indent=2, default=float))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, max(3, 0.35 * len(names) + 1)))
    top_n = imp.head(15).iloc[::-1]
    ax[0].barh(top_n["feature"], top_n["mean_abs_shap"]); ax[0].set_title("SHAP: mean |value|")
    ax[1].barh(top_n["feature"], top_n["mean_abs_lime"]); ax[1].set_title("LIME: mean |weight|")
    fig.suptitle(f"{LABELS[a.model]} / {a.block} ({a.cohort}), out-of-fold"); fig.tight_layout(); fig.savefig(out / "importance.png", dpi=160); plt.close(fig)
    try:
        xs = pd.DataFrame(meta).reindex(columns=[f"x_{n}" for n in names]).to_numpy(float)
        plt.figure(); shap.summary_plot(S, xs, feature_names=names, show=False, max_display=15)
        plt.tight_layout(); plt.savefig(out / "shap_beeswarm.png", dpi=160); plt.close()
    except Exception as e:  # plotting must never kill the run
        print("beeswarm skipped:", e)

    L_ = [f"# SHAP and LIME: {LABELS[a.model]} / {a.block} / {a.cohort}", "",
          f"{len(S)} held-out patients explained (out-of-fold, frozen repeat {a.repeat}). SHAP = PermutationExplainer on the risk score, "
          f"{a.background} background patients from the training fold. LIME = tabular regression mode, {a.lime_samples} perturbations.", "",
          "## Global importance", "", "| Feature | mean abs SHAP | rank SHAP | mean abs LIME | rank LIME |", "|---|---|---|---|---|"]
    L_ += [f"| {r.feature} | {r.mean_abs_shap:.4f} | {r.rank_shap} | {r.mean_abs_lime:.4f} | {r.rank_lime} |" for r in imp.head(15).itertuples()]
    L_ += ["", "## SHAP vs LIME agreement", "",
           f"- median per-patient Spearman correlation: {agree['median_patient_spearman']:.2f}",
           f"- mean overlap of the top-3 features: {agree['mean_top3_overlap']:.2f}",
           f"- Spearman correlation of global rankings: {agree['global_rank_spearman']:.2f}", "",
           "## Cautions", "",
           "- These are explanations of what the model uses, not causal effects.",
           "- Correlated features (e.g. stage components, volume) share credit; ranks can swap between repeats.",
           "- Foundation-model PCA components are not explained because they have no readable meaning."]
    (out / "EXPLAIN.md").write_text("\n".join(L_))
    print("\n".join(L_)); print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
